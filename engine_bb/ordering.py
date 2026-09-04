"""Move ordering over int moves: the transposition-table move first, then captures by
static exchange evaluation, then killer quiets, then the rest in generation order --
the same policy as engine/ordering.py, so the search's decisions are unchanged."""

from __future__ import annotations

import numpy as np

from bitboard import core
from engine.constants import MAX_PLY
from engine_bb.see import see

KILLER_SLOTS = 2
KILLERS_CAPACITY = MAX_PLY + 64
NO_MOVE = 0

Killers = list[list[int]]


def new_killers() -> Killers:
    return [[NO_MOVE] * KILLER_SLOTS for _ in range(KILLERS_CAPACITY)]


def record_killer(killers: Killers, ply: int, move: int) -> None:
    slot = killers[ply]
    if move == slot[0]:
        return
    slot[1] = slot[0]
    slot[0] = move


def is_capture(move: int) -> bool:
    return bool(core.move_flags(move) & core.FLAG_CAPTURE)


def _sorted_captures(state: np.ndarray, captures: list[int]) -> list[int]:
    if len(captures) <= 1:
        return captures
    return sorted(captures, key=lambda move: see(state, move), reverse=True)


def order_moves(
    state: np.ndarray, moves: list[int], tt_move: int, killer_pair: list[int]
) -> list[int]:
    tt_hit = NO_MOVE
    captures: list[int] = []
    quiets: list[int] = []
    for move in moves:
        if tt_move != NO_MOVE and move == tt_move:
            tt_hit = move
            continue
        (captures if is_capture(move) else quiets).append(move)
    killer_moves = [m for m in killer_pair if m != NO_MOVE and m in quiets]
    ordered: list[int] = []
    if tt_hit != NO_MOVE:
        ordered.append(tt_hit)
    ordered.extend(_sorted_captures(state, captures))
    ordered.extend(killer_moves)
    ordered.extend(m for m in quiets if m not in killer_moves)
    return ordered


def order_captures(state: np.ndarray, moves: list[int]) -> list[int]:
    """Order quiescence moves: captures by SEE first, any check evasions after."""
    captures: list[int] = []
    quiets: list[int] = []
    for move in moves:
        (captures if is_capture(move) else quiets).append(move)
    return _sorted_captures(state, captures) + quiets
