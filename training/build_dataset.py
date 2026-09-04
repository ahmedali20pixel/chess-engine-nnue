"""Stream a filtered subset of the Lichess position-evaluation database.

The full dump (https://database.lichess.org/#evals) is ~394M Stockfish-annotated
positions, ~21.7 GB compressed. Downloading it all just to keep the first million rows
would be wasteful, so this pipes curl straight into zstd and stops reading -- which
closes the pipe and kills the download -- as soon as it has enough valid rows. Labelling
positions with an existing engine (Stockfish, here) is explicitly allowed by the contract;
the ban is on shipping an engine inside the zip, not on what training data was built with.

Each kept line becomes {"fen": ..., "cp": ...}: the evaluation at the greatest search
depth for that position, its principal variation's score, mate scores converted to a
capped +-1000 cp and plain cp clipped to the same range (positions beyond that are all
"clearly winning" and finer resolution there doesn't change which move you'd play).

Usage: uv run python -m training.build_dataset [--target 900000] [--max-lines 2000000]
"""

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import chess

URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUTPUT = DATA_DIR / "lichess_eval_subset.jsonl"

MIN_DEPTH = 10
CP_CLIP = 1000


def best_eval(record: dict[str, Any]) -> tuple[int, dict[str, Any]] | None:
    evals = record.get("evals")
    if not evals:
        return None
    deepest = max(evals, key=lambda e: e["depth"])
    pvs = deepest.get("pvs")
    if not pvs:
        return None
    return deepest["depth"], pvs[0]


def cp_of(pv: dict[str, Any]) -> int:
    if "cp" in pv:
        return max(-CP_CLIP, min(CP_CLIP, int(pv["cp"])))
    mate = int(pv["mate"])
    return CP_CLIP if mate > 0 else -CP_CLIP


def build(target: int, max_lines: int, output: Path = OUTPUT) -> None:
    DATA_DIR.mkdir(exist_ok=True)
    seen: set[str] = set()
    kept = 0
    read = 0

    process = subprocess.Popen(
        ["bash", "-c", f"curl -s {URL} | zstd -d -c"],
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    try:
        with output.open("w") as out:
            for line in process.stdout:
                read += 1
                if read > max_lines or kept >= target:
                    break
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                fen = record.get("fen")
                if not fen or fen in seen:
                    continue
                found = best_eval(record)
                if found is None:
                    continue
                depth, pv = found
                if depth < MIN_DEPTH:
                    continue
                # fen in this dump omits the halfmove/fullmove counters; pad them back on
                # so python-chess accepts it, and so it matches what get_move receives.
                full_fen = f"{fen} 0 1"
                try:
                    chess.Board(full_fen)
                except ValueError:
                    continue
                seen.add(fen)
                out.write(json.dumps({"fen": full_fen, "cp": cp_of(pv)}) + "\n")
                kept += 1
                if kept % 50_000 == 0:
                    print(f"kept {kept:,} / read {read:,}", flush=True)
    finally:
        process.stdout.close()
        process.terminate()
        process.wait()

    print(f"done: kept {kept:,} rows from {read:,} lines -> {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=900_000)
    parser.add_argument("--max-lines", type=int, default=2_000_000)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    arguments = parser.parse_args()
    build(arguments.target, arguments.max_lines, arguments.output)


if __name__ == "__main__":
    main()
