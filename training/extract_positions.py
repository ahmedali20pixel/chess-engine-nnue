"""Sample positions from self-play PGNs -- openings and structures the agent actually
reaches, rather than only whatever the public Lichess dataset happened to cover.
Dev-only tooling.

Usage: uv run python -m training.extract_positions [--stride 2]
"""

import argparse
from pathlib import Path

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parent.parent
PGN_DIR = ROOT / "data" / "selfplay_pgn"
OUTPUT = ROOT / "data" / "selfplay_positions.txt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stride", type=int, default=2, help="keep every Nth ply")
    arguments = parser.parse_args()

    seen: set[object] = set()
    fens: list[str] = []
    paths = sorted(PGN_DIR.glob("*.pgn"))
    for path in paths:
        with path.open() as handle:
            game = chess.pgn.read_game(handle)
        if game is None:
            continue
        board = game.board()
        for ply, move in enumerate(game.mainline_moves(), start=1):
            board.push(move)
            if ply % arguments.stride != 0 or board.is_game_over():
                continue
            key = board._transposition_key()
            if key in seen:
                continue
            seen.add(key)
            fens.append(board.fen())

    OUTPUT.write_text("\n".join(fens) + "\n")
    print(f"{len(paths)} games -> {len(fens)} positions -> {OUTPUT}")


if __name__ == "__main__":
    main()
