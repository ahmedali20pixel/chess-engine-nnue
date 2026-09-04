"""Filter a TWIC PGN archive down to grandmaster-only, non-blitz games, then sample
positions from them -- the same stride/dedupe logic as extract_positions.py, just reading
a single multi-game PGN (TWIC's format) instead of one-file-per-game self-play PGNs.
Dev-only tooling.

Source: The Week in Chess (theweekinchess.com), a weekly digest of tournament games
running since 1994, widely used for exactly this purpose. TWIC issues are unfiltered
(club players through elite GMs); this script keeps only games where both players carry
the "GM" title tag and the event name doesn't look like a blitz event.

Usage: uv run python -m training.build_gm_dataset --max-games 300 [--stride 2]
"""

import argparse
from pathlib import Path

import chess
import chess.pgn

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "gm_games" / "raw" / "twic1660.pgn"
OUTPUT = ROOT / "data" / "gm_positions.txt"


def is_gm_game(headers: chess.pgn.Headers) -> bool:
    if headers.get("WhiteTitle") != "GM" or headers.get("BlackTitle") != "GM":
        return False
    return "blitz" not in headers.get("Event", "").lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-games", type=int, default=300)
    parser.add_argument("--stride", type=int, default=2, help="keep every Nth ply")
    arguments = parser.parse_args()

    seen: set[object] = set()
    fens: list[str] = []
    kept_games = 0
    with INPUT.open(encoding="utf-8", errors="replace") as handle:
        while kept_games < arguments.max_games:
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            if not is_gm_game(game.headers):
                continue
            kept_games += 1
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
    print(f"{kept_games} GM games -> {len(fens)} positions -> {OUTPUT}")


if __name__ == "__main__":
    main()
