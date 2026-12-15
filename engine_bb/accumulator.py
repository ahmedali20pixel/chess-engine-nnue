"""NNUE-style accumulator for the network's first layer. The layer's input is the 768
piece-square bits, so its pre-activation is a sum of at most 32 weight columns, of which a
move alters at most four: the moved piece's origin and destination, a capture, and a
castling rook or a promotion. The sum is therefore held on the position and updated with a
small number of column additions and subtractions for each make.

Accumulation is carried out in float32, the precision of the weights themselves. push adds
and subtracts the affected rows, and pop reverses them from the move recorded in the undo
stack, so that no per-ply copy of the vector is taken and the forward pass reads it
without conversion. Drift arising from float32 reassociation remains far below one
centipawn over a search, the accumulator being rebuilt from the position at every root.
The side-to-move and material columns fall outside the piece-square set and are applied at
evaluation time.

King-bucketed tables (training/train_sparse.py --king-buckets) replicate the 768
piece-square rows once for each bucket of the viewing side's king square, so that a view is
read from the block selected by its own king: view 0 by White's king, and the mirrored view
1 by Black's king mirrored. Such a table takes the form [buckets*768 rows, stm, material,
bias]. Since a king move may alter the mover's bucket, push stores the accumulator on
acc_stack for king moves and rebuilds it from the table, and pop restores that copy; every
other move takes the usual four-row update. Plain tables of 768 rows never touch the stack,
leaving the behaviour of the submitted network unchanged."""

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
def _king_bucket(square: int, buckets: int) -> int:
    """Same mapping as training/train_sparse.py king_bucket."""
    file = square & 7
    rank = square >> 3
    if buckets == 1:
        return 0
    if buckets == 4:
        return (1 if file >= 4 else 0) * 2 + (1 if rank <= 1 else 0)
    if buckets == 8:
        return (file >> 1) * 2 + (1 if rank <= 1 else 0)
    return (file >> 1) * 4 + min(rank, 3)


@njit(cache=False)
def _piece_rows(w1t: np.ndarray) -> int:
    """Number of piece-square rows: 768 for a plain table [768, stm, material],
    buckets*768 for a bucketed one [buckets*768, stm, material, bias]."""
    n = int(w1t.shape[0])
    return n - 2 if (n - 2) % 768 == 0 else n - 3


@njit(cache=False)
def _bases(state: np.ndarray, w1t: np.ndarray) -> tuple[int, int]:
    """Row offsets of the two views' bucket blocks (0, 0 for a plain table)."""
    buckets = _piece_rows(w1t) // 768
    if buckets <= 1:
        return 0, 0
    wk = core.king_square(state, 0)
    bk = core.king_square(state, 1)
    return _king_bucket(wk, buckets) * 768, _king_bucket(bk ^ 56, buckets) * 768


@njit(cache=False)
def refresh(state: np.ndarray, w1t: np.ndarray, b1: np.ndarray, acc: np.ndarray) -> None:
    """acc = b1 + sum of the weight columns of every occupied piece-square."""
    hidden = w1t.shape[1]
    two_views = acc.shape[0] == 2 * hidden
    base0, base1 = _bases(state, w1t)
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
                row = w1t[base0 + feature]
                for j in range(hidden):
                    acc[j] += row[j]
                if two_views:
                    row2 = w1t[base1 + _mirror(feature)]
                    for j in range(hidden):
                        acc[hidden + j] += row2[j]
            mask >>= np.uint64(1)
            square += 1


@njit(cache=False)
def _add(acc: np.ndarray, w1t: np.ndarray, feature: int, base0: int, base1: int) -> None:
    hidden = w1t.shape[1]
    row = w1t[base0 + feature]
    for j in range(hidden):
        acc[j] += row[j]
    if acc.shape[0] == 2 * hidden:
        row2 = w1t[base1 + _mirror(feature)]
        for j in range(hidden):
            acc[hidden + j] += row2[j]


@njit(cache=False)
def _sub(acc: np.ndarray, w1t: np.ndarray, feature: int, base0: int, base1: int) -> None:
    hidden = w1t.shape[1]
    row = w1t[base0 + feature]
    for j in range(hidden):
        acc[j] -= row[j]
    if acc.shape[0] == 2 * hidden:
        row2 = w1t[base1 + _mirror(feature)]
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
    """core.make plus the accumulator update. Plain table: four row updates that pop
    reverses from the undo record. Bucketed table, king move: the accumulator is
    saved on acc_stack[ply] and rebuilt from the table (bias in its last row)."""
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
    rows = _piece_rows(w1t)
    base0, base1 = _bases(state, w1t)

    if rows > 768 and moving % 6 == core.KING:
        depth = int(state[18])
        for j in range(acc.shape[0]):
            acc_stack[depth, j] = acc[j]
        core.make(state, undo, m)
        refresh(state, w1t, w1t[rows + 2], acc)
        return

    core.make(state, undo, m)

    _sub(acc, w1t, moving * 64 + frm, base0, base1)
    placed = base + promo if promo else moving
    _add(acc, w1t, placed * 64 + to, base0, base1)
    if captured != core.NO_PIECE:
        _sub(acc, w1t, captured * 64 + cap_sq, base0, base1)
    if flags & core.FLAG_CASTLE:
        for idx in range(4):
            if core.CASTLE_KING_TO[idx] == to and core.CASTLE_KING_FROM[idx] == frm:
                rook = base + core.ROOK
                _sub(acc, w1t, rook * 64 + core.CASTLE_ROOK_FROM[idx], base0, base1)
                _add(acc, w1t, rook * 64 + core.CASTLE_ROOK_TO[idx], base0, base1)


@njit(cache=False)
def pop(
    state: np.ndarray,
    undo: np.ndarray,
    acc: np.ndarray,
    acc_stack: np.ndarray,
    w1t: np.ndarray,
) -> None:
    """core.unmake plus the exact reverse of push's row updates, read from the
    undo record (move and captured piece) before the position is restored; a
    bucketed table's king move restores the copy push saved."""
    depth = int(state[18]) - 1
    m = int(undo[depth, 5])
    stored_capture = int(undo[depth, 0])
    core.unmake(state, undo)
    stm = int(state[12])
    base = 6 * stm
    frm = core.move_from(m)
    to = core.move_to(m)
    promo = core.move_promo(m)
    flags = core.move_flags(m)
    moving = core.piece_on(state, frm)
    if _piece_rows(w1t) > 768 and moving % 6 == core.KING:
        for j in range(acc.shape[0]):
            acc[j] = acc_stack[depth, j]
        return
    base0, base1 = _bases(state, w1t)  # kings are back: the pre-move blocks
    _add(acc, w1t, moving * 64 + frm, base0, base1)
    placed = base + promo if promo else moving
    _sub(acc, w1t, placed * 64 + to, base0, base1)
    if flags & core.FLAG_EP:
        cap_sq = to - 8 if stm == core.WHITE else to + 8
        _add(acc, w1t, (6 * (1 - stm) + core.PAWN) * 64 + cap_sq, base0, base1)
    elif stored_capture != core.NO_PIECE:
        _add(acc, w1t, stored_capture * 64 + to, base0, base1)
    if flags & core.FLAG_CASTLE:
        for idx in range(4):
            if core.CASTLE_KING_TO[idx] == to and core.CASTLE_KING_FROM[idx] == frm:
                rook = base + core.ROOK
                _add(acc, w1t, rook * 64 + core.CASTLE_ROOK_FROM[idx], base0, base1)
                _sub(acc, w1t, rook * 64 + core.CASTLE_ROOK_TO[idx], base0, base1)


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
    rows = _piece_rows(w1t)
    stm_row = w1t[rows]
    mat_row = w1t[rows + 1]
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
