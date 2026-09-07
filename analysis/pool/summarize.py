"""Summarise the crawled pool games (PGNs with clocks from aichessathon.com game pages).

Usage: python -m analysis.pool.summarize <pool_dir> [--fens out.txt] [--positions out.txt]

pool_dir holds pgn/<gameId>.pgn and manifest.jsonl (from scratchpad/pool/save_batch.py).
Reports: games and results per bot, move-time profile per bot (median seconds per move,
share of moves under 0.5 s), the curated opening positions in use (start FENs with
counts), and our own record against each opponent. Optionally writes the distinct start
FENs and a sample of middlegame positions from the strongest bots' games."""

from __future__ import annotations

import argparse
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import chess
import chess.pgn

CLOCK = re.compile(r"\[%clk (\d+):(\d+):(\d+(?:\.\d+)?)\]")
OUR_TEAM = "Oxchess"


def clock_seconds(comment: str) -> float | None:
    match = CLOCK.search(comment)
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pool_dir", type=Path)
    parser.add_argument("--fens", type=Path, default=None, help="write distinct start FENs")
    parser.add_argument(
        "--positions", type=Path, default=None,
        help="write middlegame positions (every other ply from ply 12) from the top bots' games",
    )
    parser.add_argument("--top", type=int, default=20, help="bots to list in the tables")
    args = parser.parse_args()

    pgn_dir = args.pool_dir / "pgn"
    results: dict[str, Counter[str]] = defaultdict(Counter)
    move_times: dict[str, list[float]] = defaultdict(list)
    start_fens: Counter[str] = Counter()
    ours: dict[str, Counter[str]] = defaultdict(Counter)
    positions: list[str] = []
    games = 0
    for path in sorted(pgn_dir.glob("*.pgn")):
        with path.open() as handle:
            game = chess.pgn.read_game(handle)
        if game is None:
            continue
        games += 1
        white, black = game.headers.get("White", "?"), game.headers.get("Black", "?")
        result = game.headers.get("Result", "*")
        start_fens[game.headers.get("FEN", chess.STARTING_FEN)] += 1
        for side, name in ((chess.WHITE, white), (chess.BLACK, black)):
            outcome = "draw"
            if result == "1-0":
                outcome = "win" if side == chess.WHITE else "loss"
            elif result == "0-1":
                outcome = "win" if side == chess.BLACK else "loss"
            results[name][outcome] += 1
        if OUR_TEAM in (white, black):
            opponent = black if white == OUR_TEAM else white
            our_side = chess.WHITE if white == OUR_TEAM else chess.BLACK
            outcome = "draw"
            if result in ("1-0", "0-1"):
                won = (result == "1-0") == (our_side == chess.WHITE)
                outcome = "win" if won else "loss"
            ours[opponent][outcome] += 1
        # move times from the clock comments: time spent = previous clock - this clock + inc
        board = game.board()
        last_clock: dict[bool, float | None] = {chess.WHITE: None, chess.BLACK: None}
        for ply, node in enumerate(game.mainline(), start=1):
            mover = board.turn
            name = white if mover == chess.WHITE else black
            clock = clock_seconds(node.comment or "")
            previous = last_clock[mover]
            if clock is not None and previous is not None:
                spent = previous - clock + 0.5
                if 0 <= spent < 200:
                    move_times[name].append(spent)
            if clock is not None:
                last_clock[mover] = clock
            board.push(node.move)
            want = args.positions is not None and ply >= 12 and ply % 2 == 0
            if want and len(board.piece_map()) > 7:
                positions.append(board.fen())

    print(f"{games} games, {len(results)} bots, {len(start_fens)} distinct start positions")
    rows = []
    for name, counter in results.items():
        played = sum(counter.values())
        score = (counter["win"] + 0.5 * counter["draw"]) / played if played else 0.0
        times = move_times.get(name, [])
        median = statistics.median(times) if times else float("nan")
        fast = sum(1 for t in times if t < 0.5) / len(times) if times else float("nan")
        rows.append((score, played, name, counter, median, fast))
    rows.sort(key=lambda r: (-r[1], -r[0]))
    header = f"{'bot':28s} {'games':>5s} {'W-D-L':>10s} {'score':>6s} {'med s/mv':>9s}"
    print("\n" + header + f" {'<0.5s':>6s}")
    for score, played, name, counter, median, fast in rows[: args.top]:
        wdl = f"{counter['win']}-{counter['draw']}-{counter['loss']}"
        line = f"{name[:28]:28s} {played:5d} {wdl:>10s} {score * 100:5.1f}% {median:9.2f}"
        print(f"{line} {fast * 100:5.0f}%")
    if ours:
        print(f"\n{OUR_TEAM} in the crawled games:")
        for opponent, counter in sorted(ours.items(), key=lambda kv: -sum(kv[1].values())):
            print(f"  vs {opponent[:28]:28s} {counter['win']}-{counter['draw']}-{counter['loss']}")
    print("\nmost common start positions:")
    for fen, count in start_fens.most_common(8):
        print(f"  {count:3d}  {fen}")
    if args.fens is not None:
        args.fens.write_text("\n".join(fen for fen, _ in start_fens.most_common()) + "\n")
        print(f"wrote {len(start_fens)} start FENs to {args.fens}")
    if args.positions is not None:
        unique = list(dict.fromkeys(positions))
        args.positions.write_text("\n".join(unique) + "\n")
        print(f"wrote {len(unique)} positions to {args.positions}")


if __name__ == "__main__":
    main()
