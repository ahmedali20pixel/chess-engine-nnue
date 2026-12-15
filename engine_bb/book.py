"""Opening book derived from this engine's own deep analysis of the platform's curated
starting positions, namely the crawled set of 308 start FENs, each of which opened at
least one rated game from round 48 onwards. Every entry records the move the engine's own
search selected under a long think of approximately twenty seconds, reaching depth 16 to
18 on the build machine against the 11 to 13 available during play. The entries cover the
side to move at each starting position, together with the reply to each of the opponent's
three most plausible first moves. No other engine contributed to its construction.

The book is stored as a JSON object of the form {fen_key: uci} in
weights/opening_book.json, where fen_key is the FEN with its move counters removed. A
retrieval returns immediately and preserves the four seconds the first move would
otherwise have consumed. Where the position is absent, the entry illegal or the file
missing, control passes to the normal search."""

from __future__ import annotations

import json
from pathlib import Path

import chess

_BOOK_PATH = Path(__file__).resolve().parent.parent / "weights" / "opening_book.json"


def _load() -> dict[str, str]:
    try:
        raw = json.loads(_BOOK_PATH.read_text())
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in raw.items()}


BOOK: dict[str, str] = _load()


def fen_key(fen: str) -> str:
    """Placement, side to move, castling rights and en-passant square."""
    return " ".join(fen.split()[:4])


def lookup(fen: str) -> str | None:
    """The book move for this position if there is one and it is legal, else None."""
    move = BOOK.get(fen_key(fen))
    if move is None:
        return None
    try:
        legal = chess.Move.from_uci(move) in chess.Board(fen).legal_moves
    except ValueError:
        return None
    return move if legal else None
