"""Per-move time budgeting: how long to think given the clock, the game phase, and how
complicated the position looks. A flag is a loss, so this stays conservative -- a fixed
safety margin, a hard cap at half the remaining clock, and 0 (move instantly) once even
the margin can't be afforded.
"""

import chess

SAFETY_MARGIN_MS = 150
ASSUMED_INCREMENT_MS = 500  # the agent contract: 0.5s/move, credited back after we move
# Real rated games (see PROGRESS.md loss analyses) run roughly 20-30 moves per side
# before a decisive moment, not 45+: the old constants under-spent by a wide margin
# relative to the actual contract clock (120s + 0.5s/move) without buying any real
# safety, since the per-move share is recomputed from the *actual* remaining clock on
# every call regardless of these constants -- a full-game simulation confirms comfortable
# time remains at these values (see PROGRESS.md, "search time-budget widening").
MIN_MOVES_LEFT = 10.0  # V9.8: spend the quarter of the clock live games left unused
MAX_MOVES_LEFT = 22.0

_NON_PAWN_VALUE = {chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900}
_STARTING_NON_PAWN_MATERIAL = 2 * (2 * 320 + 2 * 330 + 2 * 500 + 900)


def _phase(board: chess.Board) -> float:
    """1.0 at the starting material, sliding to 0.0 as pieces come off the board."""
    remaining = sum(
        _NON_PAWN_VALUE[p.piece_type]
        for p in board.piece_map().values()
        if p.piece_type in _NON_PAWN_VALUE
    )
    return min(1.0, remaining / _STARTING_NON_PAWN_MATERIAL)


def _moves_left(board: chess.Board) -> float:
    """Assume more moves remain early (spread the clock out) and fewer late (an endgame
    with most material off the board is usually closer to a result)."""
    return MIN_MOVES_LEFT + _phase(board) * (MAX_MOVES_LEFT - MIN_MOVES_LEFT)


def _complexity_factor(board: chess.Board, legal_move_count: int) -> float:
    """More legal moves, or being in check, means more for the search to sort through --
    worth a bit more time. A near-forced position needs less."""
    breadth = min(1.4, max(0.7, legal_move_count / 35.0))
    return breadth * (1.15 if board.is_check() else 1.0)


def budget_seconds(time_left_ms: int, board: chess.Board, legal_move_count: int) -> float:
    if time_left_ms <= SAFETY_MARGIN_MS:
        return 0.0
    share_ms = time_left_ms / _moves_left(board) * _complexity_factor(board, legal_move_count)
    budget_ms = share_ms + ASSUMED_INCREMENT_MS * 0.8
    budget_ms = min(budget_ms, time_left_ms * 0.5, time_left_ms - SAFETY_MARGIN_MS)
    return max(budget_ms, 0.0) / 1000.0
