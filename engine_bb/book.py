"""Opening book built from this engine's own deep analysis of the platform's curated
start positions (analysis/pool: the crawled set of 308 start FENs; every live game
since round 48 began from one of them). Each entry is the move our own search chose
with a long think (about 20 s, depth 16-18 on the build machine, against the 11-13 it
reaches live), for the side to move at a start position and for our reply to the
opponent's three most plausible first moves there. No other engine contributed.

The book is a plain JSON object {fen_key: uci} in weights/opening_book.json, where
fen_key is the FEN without its move counters. A hit returns instantly, which also banks
the four seconds the first move would have taken. A miss, an illegal entry, or a missing
file all fall through to the normal search."""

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
