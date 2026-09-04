"""The twelve handcrafted eval inputs of engine/features_ext.py computed from the
bitboard state in numba, for the runtime. Must match the Python reference integer for
integer (tests/test_features_ext.py)."""

from __future__ import annotations

import numpy as np
from numba import njit

from bitboard import core

EXTRA_COUNT = 12


@njit(cache=False)
def _file_mask(f: int) -> np.uint64:
    return core.FILE_A << np.uint64(f)


@njit(cache=False)
def _pseudo_legal_count(state: np.ndarray, color: int) -> int:
    """Pseudo-legal move count for `color` as if it were to move (castling excluded,
    exactly like python-chess's pseudo_legal_moves does not include castling? -- it
    does include castling; see the reference: it counts board.pseudo_legal_moves, which
    includes castling moves, so castling is generated here too)."""
    saved_turn = state[12]
    saved_ep = state[14]
    if int(saved_turn) != color:
        # The en-passant square belongs to the side actually to move; the other side
        # cannot capture on it (python-chess enforces this with a rank filter, our
        # generator with the assumption that ep always belongs to the mover).
        state[14] = np.uint64(core.NO_SQUARE)
    state[12] = np.uint64(color)
    scratch = np.empty(core.MAX_MOVES, dtype=np.int64)
    n = core.generate_pseudo(state, scratch, False)
    state[12] = saved_turn
    state[14] = saved_ep
    return n if n < 63 else 63


@njit(cache=False)
def extra_features(state: np.ndarray, out: np.ndarray) -> None:
    """Fills out[0:12] with the integer features (white's six, then black's six)."""
    for color in range(2):
        base = 6 * color
        own_pawns = state[base + core.PAWN]
        enemy_pawns = state[6 * (1 - color) + core.PAWN]
        king = core.king_square(state, color)
        kf = king % 8
        kr = king // 8
        forward = 1 if color == core.WHITE else -1
        shelter = 0
        open_files = 0
        for f in range(kf - 1, kf + 2):
            if f < 0 or f > 7:
                continue
            if own_pawns & _file_mask(f) == core.ZERO:
                open_files += 1
            for step in (1, 2):
                r = kr + step * forward
                if 0 <= r < 8 and (own_pawns & core.bit(r * 8 + f)):
                    shelter += 1
        passed = 0
        best = 0
        pawns = own_pawns
        while pawns:
            sq = core.lsb(pawns)
            pawns &= pawns - core.ONE
            f = sq % 8
            r = sq // 8
            blocked = False
            span = core.ZERO
            for ff in range(f - 1, f + 2):
                if 0 <= ff < 8:
                    span |= _file_mask(ff)
            if color == core.WHITE:
                ahead = core.ALL << np.uint64(8 * (r + 1)) if r < 7 else core.ZERO
            else:
                ahead = core.ALL >> np.uint64(8 * (8 - r)) if r > 0 else core.ZERO
            if enemy_pawns & span & ahead:
                blocked = True
            if not blocked:
                passed += 1
                relative = r if color == core.WHITE else 7 - r
                if relative > best:
                    best = relative
        mobility = _pseudo_legal_count(state, color)
        rights = int(state[13])
        can_castle = 1 if (rights >> (2 * color)) & 3 else 0
        out[6 * color + 0] = shelter
        out[6 * color + 1] = open_files
        out[6 * color + 2] = passed
        out[6 * color + 3] = best
        out[6 * color + 4] = mobility
        out[6 * color + 5] = can_castle
