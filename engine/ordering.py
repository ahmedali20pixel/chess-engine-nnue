"""Move ordering: the transposition-table move first, then captures by static exchange
evaluation (the full exchange sequence on the target square, not just first-capture
value), then killer quiets, then everything else in generation order.

Alpha-beta only earns its keep when good moves come first, so this runs at every node.
"""

import chess

from engine.constants import MAX_PLY
from engine.see import see

KILLER_SLOTS = 2

MoveKey = tuple[int, int, int | None]
Killers = list[list[chess.Move | None]]


def move_key(move: chess.Move | None) -> MoveKey | None:
    if move is None:
        return None
    return (move.from_square, move.to_square, move.promotion)



# Check extensions in search.py let a forcing line recurse deeper than the nominal
# search depth, so the ply actually reached can exceed MAX_PLY -- generous headroom
# here so a long checking sequence indexes safely instead of crashing the agent.
KILLERS_CAPACITY = MAX_PLY + 64


def new_killers() -> Killers:
    return [[None] * KILLER_SLOTS for _ in range(KILLERS_CAPACITY)]


def record_killer(killers: Killers, ply: int, move: chess.Move) -> None:
    slot = killers[ply]
    if move == slot[0]:
        return
    slot[1] = slot[0]
    slot[0] = move


def _sorted_captures(board: chess.Board, captures: list[chess.Move]) -> list[chess.Move]:
    if len(captures) <= 1:
        return captures
    return sorted(captures, key=lambda move: see(board, move), reverse=True)


def order_moves(
    board: chess.Board,
    moves: list[chess.Move],
    tt_move: MoveKey | None,
    killer_pair: list[chess.Move | None],
) -> list[chess.Move]:
    tt_hit: chess.Move | None = None
    captures: list[chess.Move] = []
    quiets: list[chess.Move] = []
    for move in moves:
        if tt_move is not None and move_key(move) == tt_move:
            tt_hit = move
            continue
        (captures if board.is_capture(move) else quiets).append(move)

    killer_moves = [m for m in killer_pair if m is not None and m in quiets]
    ordered: list[chess.Move] = []
    if tt_hit is not None:
        ordered.append(tt_hit)
    ordered.extend(_sorted_captures(board, captures))
    ordered.extend(killer_moves)
    ordered.extend(m for m in quiets if m not in killer_moves)
    return ordered


def order_captures(board: chess.Board, moves: list[chess.Move]) -> list[chess.Move]:
    """Order quiescence moves: captures by SEE first, any check evasions after."""
    captures: list[chess.Move] = []
    quiets: list[chess.Move] = []
    for move in moves:
        (captures if board.is_capture(move) else quiets).append(move)
    return _sorted_captures(board, captures) + quiets
