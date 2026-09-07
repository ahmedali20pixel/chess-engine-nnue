"""Per-move time budgeting on the bitboard state. Identical formula and constants to
engine/clock.py (widened budget, MIN/MAX_MOVES_LEFT 12/28, half-clock clamp, safety
margin); only the inputs are read from the state array instead of a chess.Board."""

from __future__ import annotations

import numpy as np

from bitboard import core

SAFETY_MARGIN_MS = 150
ASSUMED_INCREMENT_MS = 500
MIN_MOVES_LEFT = 10.0  # candidate: live games leave 20-68 s unused; spend it
MAX_MOVES_LEFT = 22.0
# Clock role retest: late-game reserve (candidate I, rejected on the python-chess
# engine at +3 =0 -7). The share is computed on (clock - 20s) while the clock is above
# 40s, tapering to the real clock below that.
RESERVE_MS = 8_000
_STARTING_NON_PAWN_MATERIAL = 2 * (2 * 320 + 2 * 330 + 2 * 500 + 900)


def _phase(state: np.ndarray) -> float:
    remaining = core.non_pawn_material(state, 0) + core.non_pawn_material(state, 1)
    return min(1.0, remaining / _STARTING_NON_PAWN_MATERIAL)


def _moves_left(state: np.ndarray) -> float:
    return MIN_MOVES_LEFT + _phase(state) * (MAX_MOVES_LEFT - MIN_MOVES_LEFT)


def _complexity_factor(in_check: bool, legal_move_count: int) -> float:
    breadth = min(1.4, max(0.7, legal_move_count / 35.0))
    return breadth * (1.15 if in_check else 1.0)


def _planning_clock_ms(time_left_ms: int) -> float:
    if time_left_ms >= 2 * RESERVE_MS:
        return float(time_left_ms - RESERVE_MS)
    return float(time_left_ms) * 0.5 + float(time_left_ms) * 0.5 * (
        time_left_ms / (2 * RESERVE_MS)
    )


def budget_seconds(
    time_left_ms: int, state: np.ndarray, legal_move_count: int, in_check: bool
) -> float:
    if time_left_ms <= SAFETY_MARGIN_MS:
        return 0.0
    planning_ms = _planning_clock_ms(time_left_ms)
    share_ms = planning_ms / _moves_left(state) * _complexity_factor(in_check, legal_move_count)
    budget_ms = share_ms + ASSUMED_INCREMENT_MS * 0.8
    budget_ms = min(budget_ms, time_left_ms * 0.5, time_left_ms - SAFETY_MARGIN_MS)
    return max(budget_ms, 0.0) / 1000.0
