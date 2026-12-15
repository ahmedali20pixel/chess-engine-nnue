"""Quiescence search compiled with numba, reproducing the semantics of
Searcher._quiescence in search.py exactly, so that node counts and scores are unchanged.
In check it searches every legal evasion, with captures ordered first by static exchange
evaluation. Otherwise it stands pat on the accumulator evaluation and searches captures
alone, discarding those that lose material by static exchange evaluation and those unable
to reach alpha even with a margin of DELTA_MARGIN; promotions are retained in all cases
and searched first. Quiescence accounts for approximately two thirds of all nodes, and
evaluating it without a Python frame for each node accounts for much of the compiled
engine's advantage. The clock is examined by the Python caller between calls, a single
quiescence subtree amounting to a few thousand nodes at most."""

from __future__ import annotations

import numpy as np
from numba import njit

from bitboard import core
from engine.constants import INF, MATE
from engine_bb import accumulator
from engine_bb.accumulator import forward_from_accumulator
from engine_bb.nn_eval_ext import forward_ext
from engine_bb.see import see

DELTA_MARGIN = 200
_VALUES = np.array([100, 320, 330, 500, 900, 0], dtype=np.int64)


@njit(cache=False)
def _evaluate(
    state: np.ndarray,
    acc: np.ndarray,
    weights: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float],
    correction_weight: float,
    extended: bool,
    cap: float,
    extra: np.ndarray,
) -> int:
    w1t, w2, b2, w3, b3 = weights
    if extended:
        output, material = forward_ext(state, acc, extra, w1t, w2, b2, w3, b3, cap)
    else:
        output, material = forward_from_accumulator(state, acc, w1t, w2, b2, w3, b3, cap)
    white_score = material + correction_weight * (output - material)
    return int(white_score if int(state[12]) == 0 else -white_score)


@njit(cache=False)
def _capture_gain(state: np.ndarray, move: int) -> int:
    if core.move_flags(move) & core.FLAG_EP:
        return 100
    victim = core.piece_on(state, core.move_to(move))
    return _VALUES[victim % 6] if victim != core.NO_PIECE else 0


@njit(cache=False)
def _sort_desc(moves: np.ndarray, keys: np.ndarray, n: int) -> None:
    """Stable insertion sort by key, descending, in place (n is small)."""
    for i in range(1, n):
        m = moves[i]
        k = keys[i]
        j = i - 1
        while j >= 0 and keys[j] < k:
            moves[j + 1] = moves[j]
            keys[j + 1] = keys[j]
            j -= 1
        moves[j + 1] = m
        keys[j + 1] = k


@njit(cache=False, nogil=True)
def quiescence(
    state: np.ndarray,
    undo: np.ndarray,
    acc: np.ndarray,
    acc_stack: np.ndarray,
    alpha: int,
    beta: int,
    ply: int,
    nodes: np.ndarray,
    weights: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float],
    correction_weight: float,
    scratch_moves: np.ndarray,
    scratch_keys: np.ndarray,
    extended: bool,
    cap: float,
    extra: np.ndarray,
    abort: np.ndarray,
) -> int:
    """scratch_moves / scratch_keys are per-ply buffers (rows indexed by ply) owned by
    the Position, so no node allocates. extended/cap/extra select the network. abort[0]
    != 0 (set by a timer or the ponder stop from another thread) ends the search: the
    value returned is then meaningless and the caller discards the iteration."""
    nodes[0] += 1
    if abort[0] != 0:
        return 0
    w1t = weights[0]
    row = ply if ply < scratch_moves.shape[0] else scratch_moves.shape[0] - 1
    moves = scratch_moves[row]
    keys = scratch_keys[row]

    if core.in_check(state):
        n = core.generate_legal(state, undo, moves, False)
        if n == 0:
            return -MATE + ply
        for i in range(n):
            m = moves[i]
            keys[i] = 2_000_000 + see(state, m) if core.move_flags(m) & core.FLAG_CAPTURE else 0
        kept = n
    else:
        stand_pat = _evaluate(state, acc, weights, correction_weight, extended, cap, extra)
        if stand_pat >= beta:
            return stand_pat
        if stand_pat > alpha:
            alpha = stand_pat
        n = core.generate_pseudo(state, moves, True)  # legality is tested on push
        if n == 0:
            # Stalemate at the horizon: with lazy legality the main search no longer
            # sees it at depth 0, so check it here where it is cheap enough to matter
            # (the mover has at most three pieces besides the king).
            stm = int(state[12])
            if (
                core.popcount(core.occupancy(state, stm)) <= 4
                and core.generate_legal(state, undo, moves, False) == 0
            ):
                return 0
            return alpha
        kept = 0
        for i in range(n):
            m = moves[i]
            if core.move_promo(m) == 0:
                exchange = see(state, m)
                if exchange < 0:
                    continue
                if stand_pat + _capture_gain(state, m) + DELTA_MARGIN < alpha:
                    continue
                moves[kept] = m
                keys[kept] = exchange
            else:
                moves[kept] = m
                keys[kept] = INF
            kept += 1

    _sort_desc(moves, keys, kept)
    mover = int(state[12])
    for idx in range(kept):
        m = moves[idx]
        accumulator.push(state, undo, m, acc, acc_stack, w1t)
        if core.is_attacked(state, core.king_square(state, mover), 1 - mover):
            accumulator.pop(state, undo, acc, acc_stack, w1t)
            continue  # illegal capture: left the king in check
        score = -quiescence(
            state, undo, acc, acc_stack, -beta, -alpha, ply + 1, nodes, weights,
            correction_weight, scratch_moves, scratch_keys, extended, cap, extra, abort,
        )
        accumulator.pop(state, undo, acc, acc_stack, w1t)
        if score >= beta:
            return score
        if score > alpha:
            alpha = score
    return alpha
