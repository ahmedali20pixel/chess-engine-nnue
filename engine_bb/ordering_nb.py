"""Move ordering performed in a single compiled call. The policy follows ordering.py:
the transposition-table move, then captures by static exchange evaluation in descending
order, then the killers, then the remainder in generation order. It is expressed as a sort
key for each move followed by a stable sort, so that the Python search loop no longer
inspects each move repeatedly in order to place it."""

from __future__ import annotations

import numpy as np
from numba import njit

from bitboard import core
from engine_bb.see import see

_TT_RANK = 3_000_000
_CAPTURE_BASE = 2_000_000
_KILLER_RANK = 1_000_000


@njit(cache=False)
def _keys(
    state: np.ndarray, moves: np.ndarray, n: int, tt_move: int, killer0: int, killer1: int
) -> np.ndarray:
    keys = np.empty(n, dtype=np.int64)
    for i in range(n):
        m = moves[i]
        if tt_move != 0 and m == tt_move:
            keys[i] = _TT_RANK
        elif core.move_flags(m) & core.FLAG_CAPTURE:
            keys[i] = _CAPTURE_BASE + see(state, m)
        elif m == killer0:
            keys[i] = _KILLER_RANK + 1
        elif m == killer1:
            keys[i] = _KILLER_RANK
        else:
            keys[i] = 0
    return keys


@njit(cache=False)
def order_moves_array(
    state: np.ndarray, moves: np.ndarray, n: int, tt_move: int, killer0: int, killer1: int
) -> np.ndarray:
    keys = _keys(state, moves, n, tt_move, killer0, killer1)
    # Stable sort so equal keys keep generation order, exactly like the list version.
    order = np.argsort(-keys, kind="mergesort")
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        out[i] = moves[order[i]]
    return out


@njit(cache=False)
def order_moves_history(
    state: np.ndarray,
    moves: np.ndarray,
    n: int,
    tt_move: int,
    killer0: int,
    killer1: int,
    history: np.ndarray,
) -> np.ndarray:
    """order_moves_array with quiets ranked by the history table (side, from, to)
    instead of generation order."""
    keys = _keys(state, moves, n, tt_move, killer0, killer1)
    side = int(state[12])
    for i in range(n):
        if keys[i] == 0:
            m = moves[i]
            keys[i] = history[side, core.move_from(m), core.move_to(m)]
    order = np.argsort(-keys, kind="mergesort")
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        out[i] = moves[order[i]]
    return out


@njit(cache=False)
def order_captures_array(state: np.ndarray, moves: np.ndarray, n: int) -> np.ndarray:
    """Quiescence ordering: captures by SEE first, any evasions after."""
    keys = np.empty(n, dtype=np.int64)
    for i in range(n):
        m = moves[i]
        if core.move_flags(m) & core.FLAG_CAPTURE:
            keys[i] = _CAPTURE_BASE + see(state, m)
        else:
            keys[i] = 0
    order = np.argsort(-keys, kind="mergesort")
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        out[i] = moves[order[i]]
    return out
