"""NNUE-style accumulator for the network's first layer. The first layer's input is
the 768 piece-square bits, so its pre-activation is a sum of at most 32 weight columns;
a move changes at most four of those (moved piece from/to, a capture, a castling rook or
a promotion), so the sum is kept on the position and updated with a handful of column
adds and subtracts per make, and restored from a per-ply copy on unmake.

Accumulation is in float64 in both this path and the from-scratch forward pass
(engine/nn_eval.py), so the two are bit-identical: float64 sums of a few dozen
float32-representable values are exact, and subtracting a value that was added
restores the previous sum exactly. The side-to-move and material columns are not
piece-square terms and are applied at evaluation time."""

from __future__ import annotations

import numpy as np
from numba import njit

from bitboard import core

HIDDEN = 256


@njit(cache=False)
def _mirror(feature: int) -> int:
    """The same piece-square seen from the other side: colour swapped, ranks flipped."""
    plane = feature // 64
    square = feature % 64
    return ((plane + 6) % 12) * 64 + (square ^ 56)


@njit(cache=False)
def refresh(state: np.ndarray, w1t: np.ndarray, b1: np.ndarray, acc: np.ndarray) -> None:
    """acc = b1 + sum of the weight columns of every occupied piece-square."""
    hidden = w1t.shape[1]
    two_views = acc.shape[0] == 2 * hidden
    for j in range(hidden):
        acc[j] = b1[j]
        if two_views:
            acc[hidden + j] = b1[j]
    for plane in range(12):
        mask = state[plane]
        square = 0
        while mask:
            if mask & np.uint64(1):
                feature = plane * 64 + square
                row = w1t[feature]
                for j in range(hidden):
                    acc[j] += row[j]
                if two_views:
                    row2 = w1t[_mirror(feature)]
                    for j in range(hidden):
                        acc[hidden + j] += row2[j]
            mask >>= np.uint64(1)
            square += 1


@njit(cache=False)
def _add(acc: np.ndarray, w1t: np.ndarray, feature: int) -> None:
    hidden = w1t.shape[1]
    row = w1t[feature]
    for j in range(hidden):
        acc[j] += row[j]
    if acc.shape[0] == 2 * hidden:
        row2 = w1t[_mirror(feature)]
        for j in range(hidden):
            acc[hidden + j] += row2[j]


@njit(cache=False)
def _sub(acc: np.ndarray, w1t: np.ndarray, feature: int) -> None:
    hidden = w1t.shape[1]
    row = w1t[feature]
    for j in range(hidden):
        acc[j] -= row[j]
    if acc.shape[0] == 2 * hidden:
        row2 = w1t[_mirror(feature)]
        for j in range(hidden):
            acc[hidden + j] -= row2[j]


@njit(cache=False)
def push(
    state: np.ndarray,
    undo: np.ndarray,
    m: int,
    acc: np.ndarray,
    acc_stack: np.ndarray,
    w1t: np.ndarray,
) -> None:
    """core.make plus the accumulator update. Saves the pre-move accumulator on
    acc_stack[depth] so pop can restore it with a copy."""
    depth = int(state[18])
    for j in range(acc.shape[0]):
        acc_stack[depth, j] = acc[j]

    stm = int(state[12])
    base = 6 * stm
    frm = core.move_from(m)
    to = core.move_to(m)
    promo = core.move_promo(m)
    flags = core.move_flags(m)
    moving = core.piece_on(state, frm)
    captured = core.NO_PIECE
    cap_sq = to
    if flags & core.FLAG_EP:
        cap_sq = to - 8 if stm == core.WHITE else to + 8
        captured = 6 * (1 - stm) + core.PAWN
    elif flags & core.FLAG_CAPTURE:
        captured = core.piece_on(state, to)

    core.make(state, undo, m)

    _sub(acc, w1t, moving * 64 + frm)
    placed = base + promo if promo else moving
    _add(acc, w1t, placed * 64 + to)
    if captured != core.NO_PIECE:
        _sub(acc, w1t, captured * 64 + cap_sq)
    if flags & core.FLAG_CASTLE:
        for idx in range(4):
            if core.CASTLE_KING_TO[idx] == to and core.CASTLE_KING_FROM[idx] == frm:
                rook = base + core.ROOK
                _sub(acc, w1t, rook * 64 + core.CASTLE_ROOK_FROM[idx])
                _add(acc, w1t, rook * 64 + core.CASTLE_ROOK_TO[idx])


@njit(cache=False)
def pop(state: np.ndarray, undo: np.ndarray, acc: np.ndarray, acc_stack: np.ndarray) -> None:
    core.unmake(state, undo)
    depth = int(state[18])
    for j in range(acc.shape[0]):
        acc[j] = acc_stack[depth, j]


@njit(cache=False)
def push_null(state: np.ndarray, undo: np.ndarray) -> None:
    core.make_null(state, undo)  # pieces unchanged: the accumulator is untouched


@njit(cache=False)
def pop_null(state: np.ndarray, undo: np.ndarray) -> None:
    core.unmake_null(state, undo)


@njit(cache=False, fastmath=True)
def forward_from_accumulator(
    state: np.ndarray,
    acc: np.ndarray,
    w1t: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    w3: np.ndarray,
    b3: float,
    cap: float = 200.0,
) -> tuple[float, float]:
    """(white-perspective network output, raw material) from the accumulator: the
    side-to-move and material columns, ReLU, then the two dense layers. `cap` scales
    the tanh output (the trained net's own cap, from its npz; 200 for the base net)."""
    material = 0
    for plane in range(12):
        value = core_value(plane)
        sign = 1 if plane < 6 else -1
        material += sign * value * core.popcount(state[plane])
    size = w1t.shape[1]
    two_views = acc.shape[0] == 2 * size
    white_to_move = int(state[12]) == 0
    # Two-view net: the mover's view, mover-signed material, no side flag; the output
    # is then from the mover's side and is flipped back to White's below.
    offset = size if (two_views and not white_to_move) else 0
    mover_material = material if (white_to_move or not two_views) else -material
    # float32 from here on, with the branch hoisted out of the loops so numba
    # vectorises: 0.8 us per call instead of 4.9 (measured Sep 5; the forward pass
    # was ~60% of node time).
    material_feature = np.float32(mover_material / 1000.0)
    hidden = np.empty(size, dtype=np.float32)
    stm_row = w1t[768]
    mat_row = w1t[769]
    add_stm = white_to_move or two_views
    zero = np.float32(0.0)
    for j in range(size):
        h = np.float32(acc[offset + j]) + mat_row[j] * material_feature
        if add_stm:
            h += stm_row[j]
        hidden[j] = h if h > zero else zero
    out = np.float32(b3)
    for i in range(32):
        row2 = w2[i]
        s = b2[i]
        for j in range(size):
            s += row2[j] * hidden[j]
        if s > zero:
            out += w3[i] * s
    correction = cap * np.tanh(out)
    if two_views and not white_to_move:
        correction = -correction
    return material * 1.0 + correction, material * 1.0


@njit(cache=False)
def core_value(plane: int) -> int:
    piece_type = plane % 6
    if piece_type == 0:
        return 100
    if piece_type == 1:
        return 320
    if piece_type == 2:
        return 330
    if piece_type == 3:
        return 500
    if piece_type == 4:
        return 900
    return 0
