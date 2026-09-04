"""Label self-play positions with local Stockfish -- the same evaluation source
(Stockfish) that produced the original Lichess eval dataset, just run locally since these
positions won't be in Lichess's cache. Dev-only: the binary and its output live entirely
under data/, never referenced by agent.py or engine/.

Usage: uv run python -m training.label_with_stockfish [--depth 18]
       uv run python -m training.label_with_stockfish \
           --positions data/gm_positions.txt --output data/gm_subset.jsonl
"""

import argparse
import json
import time
from pathlib import Path

import chess
import chess.engine

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_POSITIONS = ROOT / "data" / "selfplay_positions.txt"
STOCKFISH = ROOT / "data" / "stockfish" / "stockfish" / "stockfish-macos-m1-apple-silicon"
DEFAULT_OUTPUT = ROOT / "data" / "selfplay_subset.jsonl"
CP_CLIP = 1000


def label(fen: str, engine: chess.engine.SimpleEngine, depth: int) -> int:
    board = chess.Board(fen)
    info = engine.analyse(board, chess.engine.Limit(depth=depth))
    score = info["score"].white()
    if score.is_mate():
        mate = score.mate()
        assert mate is not None
        return CP_CLIP if mate > 0 else -CP_CLIP
    cp = score.score()
    assert cp is not None
    return max(-CP_CLIP, min(CP_CLIP, cp))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=18)
    parser.add_argument("--positions", type=Path, default=DEFAULT_POSITIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()

    fens = [line for line in arguments.positions.read_text().splitlines() if line.strip()]
    engine = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH))
    started = time.monotonic()
    try:
        with arguments.output.open("w") as out:
            for i, fen in enumerate(fens):
                cp = label(fen, engine, arguments.depth)
                out.write(json.dumps({"fen": fen, "cp": cp}) + "\n")
                if (i + 1) % 50 == 0:
                    elapsed = time.monotonic() - started
                    rate = (i + 1) / elapsed
                    print(f"labeled {i + 1}/{len(fens)} ({elapsed:.1f}s, {rate:.1f}/s)", flush=True)
    finally:
        engine.quit()
    elapsed = time.monotonic() - started
    print(
        f"done: {len(fens)} positions -> {arguments.output} "
        f"in {elapsed:.1f}s ({elapsed / max(len(fens), 1):.3f}s/position)"
    )


if __name__ == "__main__":
    main()
