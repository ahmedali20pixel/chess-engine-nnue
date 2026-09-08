"""Tablebase bridge: the only place (besides FEN parsing at get_move) where a
python-chess board is built. Probing happens only with five or fewer pieces on the
board, i.e. a handful of times per game, so the conversion cost is irrelevant, and the
probe logic itself stays the validated engine/tablebase.py (WDL first, then zeroing
moves, then moves that leave no capture, then DTZ)."""

from __future__ import annotations

import chess

from bitboard import core
from bitboard.position import Position, move_uci
from engine.tablebase import probe_move as _probe_python_chess
from engine.tablebase import remember as _remember_python_chess

MAX_PIECES = 5


def remember(position: Position, move: int = 0) -> None:
    """Record the position (after `move`, if given) in the game history the tablebase
    consults to avoid repetitions. Called at every root and for every move played."""
    board = chess.Board(position.fen())
    if move:
        board.push_uci(move_uci(move))
    _remember_python_chess(board)


def probe_move(position: Position) -> int:
    """The tablebase move as an int move, or engine_bb.ordering.NO_MOVE (0)."""
    if core.piece_count(position.state) > MAX_PIECES:
        return 0
    board = chess.Board(position.fen())
    move = _probe_python_chess(board)
    if move is None:
        return 0
    return position.parse_uci(move.uci())
