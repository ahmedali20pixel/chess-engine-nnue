"""Bitboard chess core, compiled with numba. Written from first principles and the
standard published techniques (piece bitboards, precomputed leaper tables, ray attacks
with blocker scans, make/unmake with an undo stack, Zobrist hashing); no code from any
existing engine.

State is a flat uint64 array so every function here is a plain njit function over
numpy arrays (jitclass compile times are far worse and the platform gives us no numba
cache, so everything below compiles cold at import, every game):

    s[0..11]  piece bitboards: white P N B R Q K = 0..5, black P N B R Q K = 6..11
    s[12]     side to move: 0 white, 1 black
    s[13]     castling rights bits: 1 white O-O, 2 white O-O-O, 4 black O-O, 8 black O-O-O
    s[14]     en-passant target square, or 64 for none
    s[15]     halfmove clock
    s[16]     fullmove number
    s[17]     Zobrist key of pieces + side + castling (the en-passant term is added on
              demand by transposition_key(), with python-chess's "only if a legal
              en-passant capture exists" semantics)
    s[18]     undo-stack depth

Moves are ints: from | to << 6 | promotion << 12 | flags << 16, where promotion is the
piece type 1..4 (N B R Q, 0 = none) and flags are bit 0 capture, bit 1 en passant,
bit 2 castle, bit 3 double pawn push. Squares are 0..63 with a1 = 0, h1 = 7, a8 = 56.
"""

from __future__ import annotations

import numpy as np
from numba import njit

# ---------------------------------------------------------------------------- constants

WHITE = 0
BLACK = 1
PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 0, 1, 2, 3, 4, 5
NO_PIECE = 12
NO_SQUARE = 64

FLAG_CAPTURE = 1
FLAG_EP = 2
FLAG_CASTLE = 4
FLAG_DOUBLE = 8

STATE_SIZE = 24
UNDO_WIDTH = 6  # captured piece, castling, ep, halfmove, key, move
MAX_UNDO = 1024
MAX_MOVES = 256

ONE = np.uint64(1)
ZERO = np.uint64(0)
ALL = np.uint64(0xFFFFFFFFFFFFFFFF)

FILE_A = np.uint64(0x0101010101010101)
FILE_H = np.uint64(0x8080808080808080)
RANK_1 = np.uint64(0x00000000000000FF)
RANK_2 = np.uint64(0x000000000000FF00)
RANK_4 = np.uint64(0x00000000FF000000)
RANK_5 = np.uint64(0x000000FF00000000)
RANK_7 = np.uint64(0x00FF000000000000)
RANK_8 = np.uint64(0xFF00000000000000)

# Ray directions, indexed 0..7. Positive rays (index increases along the ray) come
# first so the blocker scan knows whether to take the lowest or highest set bit.
DIRS = (
    (8, 0, 1), (9, 1, 1), (1, 1, 0), (7, -1, 1),
    (-8, 0, -1), (-9, -1, -1), (-1, -1, 0), (-7, 1, -1),
)
# (delta, dfile, drank); rays 0..3 are positive, 4..7 negative.


def _build_tables() -> tuple[np.ndarray, ...]:
    knight = np.zeros(64, dtype=np.uint64)
    king = np.zeros(64, dtype=np.uint64)
    pawn_attacks = np.zeros((2, 64), dtype=np.uint64)
    rays = np.zeros((8, 64), dtype=np.uint64)
    between = np.zeros((64, 64), dtype=np.uint64)
    for sq in range(64):
        f, r = sq % 8, sq // 8
        for df, dr in ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)):
            nf, nr = f + df, r + dr
            if 0 <= nf < 8 and 0 <= nr < 8:
                knight[sq] |= np.uint64(1) << np.uint64(nr * 8 + nf)
        for df in (-1, 0, 1):
            for dr in (-1, 0, 1):
                if df == 0 and dr == 0:
                    continue
                nf, nr = f + df, r + dr
                if 0 <= nf < 8 and 0 <= nr < 8:
                    king[sq] |= np.uint64(1) << np.uint64(nr * 8 + nf)
        for df in (-1, 1):
            nf = f + df
            if 0 <= nf < 8:
                if r + 1 < 8:
                    pawn_attacks[WHITE, sq] |= np.uint64(1) << np.uint64((r + 1) * 8 + nf)
                if r - 1 >= 0:
                    pawn_attacks[BLACK, sq] |= np.uint64(1) << np.uint64((r - 1) * 8 + nf)
        for d, (_, df, dr) in enumerate(DIRS):
            nf, nr = f + df, r + dr
            while 0 <= nf < 8 and 0 <= nr < 8:
                rays[d, sq] |= np.uint64(1) << np.uint64(nr * 8 + nf)
                nf, nr = nf + df, nr + dr
    for a in range(64):
        for d in range(8):
            ray = rays[d, a]
            path = np.uint64(0)
            f, r = a % 8, a // 8
            _, df, dr = DIRS[d]
            nf, nr = f + df, r + dr
            while 0 <= nf < 8 and 0 <= nr < 8:
                b = nr * 8 + nf
                between[a, b] = path
                path |= np.uint64(1) << np.uint64(b)
                nf, nr = nf + df, nr + dr
            _ = ray
    return knight, king, pawn_attacks, rays, between


KNIGHT_ATTACKS, KING_ATTACKS, PAWN_ATTACKS, RAYS, BETWEEN = _build_tables()

_rng = np.random.default_rng(20260905)
Z_PIECE = _rng.integers(0, 2**63 - 1, size=(12, 64), dtype=np.int64).astype(np.uint64)
Z_SIDE = np.uint64(_rng.integers(0, 2**63 - 1, dtype=np.int64))
Z_CASTLE = _rng.integers(0, 2**63 - 1, size=16, dtype=np.int64).astype(np.uint64)
Z_EP = _rng.integers(0, 2**63 - 1, size=8, dtype=np.int64).astype(np.uint64)

# Castling helpers: (king from, king to, rook from, rook to, must-be-empty mask,
# must-not-be-attacked squares) per rights bit.
CASTLE_KING_FROM = np.array([4, 4, 60, 60], dtype=np.int64)
CASTLE_KING_TO = np.array([6, 2, 62, 58], dtype=np.int64)
CASTLE_ROOK_FROM = np.array([7, 0, 63, 56], dtype=np.int64)
CASTLE_ROOK_TO = np.array([5, 3, 61, 59], dtype=np.int64)
CASTLE_EMPTY = np.array(
    [
        (1 << 5) | (1 << 6),
        (1 << 1) | (1 << 2) | (1 << 3),
        (1 << 61) | (1 << 62),
        (1 << 57) | (1 << 58) | (1 << 59),
    ],
    dtype=np.uint64,
)
CASTLE_SAFE_A = np.array([5, 3, 61, 59], dtype=np.int64)  # squares the king crosses
CASTLE_SAFE_B = np.array([6, 2, 62, 58], dtype=np.int64)  # and lands on
# Rights lost when a piece leaves or a capture happens on a square.
RIGHTS_MASK = np.full(64, 15, dtype=np.int64)
RIGHTS_MASK[4] = 15 & ~3
RIGHTS_MASK[0] = 15 & ~2
RIGHTS_MASK[7] = 15 & ~1
RIGHTS_MASK[60] = 15 & ~12
RIGHTS_MASK[56] = 15 & ~8
RIGHTS_MASK[63] = 15 & ~4


# ------------------------------------------------------------------------- bit helpers


@njit(cache=False)
def bit(sq: int) -> np.uint64:
    return ONE << np.uint64(sq)


@njit(cache=False)
def lsb(x: np.uint64) -> int:
    """Index of the lowest set bit; x must be non-zero."""
    n = 0
    if x & np.uint64(0xFFFFFFFF) == ZERO:
        n += 32
        x >>= np.uint64(32)
    if x & np.uint64(0xFFFF) == ZERO:
        n += 16
        x >>= np.uint64(16)
    if x & np.uint64(0xFF) == ZERO:
        n += 8
        x >>= np.uint64(8)
    if x & np.uint64(0xF) == ZERO:
        n += 4
        x >>= np.uint64(4)
    if x & np.uint64(0x3) == ZERO:
        n += 2
        x >>= np.uint64(2)
    if x & np.uint64(0x1) == ZERO:
        n += 1
    return n


@njit(cache=False)
def msb(x: np.uint64) -> int:
    """Index of the highest set bit; x must be non-zero."""
    n = 0
    if x > np.uint64(0xFFFFFFFF):
        n += 32
        x >>= np.uint64(32)
    if x > np.uint64(0xFFFF):
        n += 16
        x >>= np.uint64(16)
    if x > np.uint64(0xFF):
        n += 8
        x >>= np.uint64(8)
    if x > np.uint64(0xF):
        n += 4
        x >>= np.uint64(4)
    if x > np.uint64(0x3):
        n += 2
        x >>= np.uint64(2)
    if x > np.uint64(0x1):
        n += 1
    return n


@njit(cache=False)
def popcount(x: np.uint64) -> int:
    n = 0
    while x:
        x &= x - ONE
        n += 1
    return n


# ---------------------------------------------------------------------------- attacks


@njit(cache=False)
def ray_attacks(sq: int, occupied: np.uint64, first_dir: int, last_dir: int) -> np.uint64:
    """Union of ray attacks from `sq` over directions first_dir..last_dir-1, stopped by
    the first blocker on each ray (the blocker square itself is included)."""
    attacks = ZERO
    for d in range(first_dir, last_dir):
        ray = RAYS[d, sq]
        blockers = ray & occupied
        if blockers:
            first = lsb(blockers) if d < 4 else msb(blockers)
            ray ^= RAYS[d, first]
        attacks |= ray
    return np.uint64(attacks)


@njit(cache=False)
def bishop_attacks(sq: int, occupied: np.uint64) -> np.uint64:
    # diagonals are directions 1 (NE), 3 (NW), 5 (SW), 7 (SE)
    attacks = ZERO
    for d in (1, 3, 5, 7):
        ray = RAYS[d, sq]
        blockers = ray & occupied
        if blockers:
            first = lsb(blockers) if d < 4 else msb(blockers)
            ray ^= RAYS[d, first]
        attacks |= ray
    return attacks


@njit(cache=False)
def rook_attacks(sq: int, occupied: np.uint64) -> np.uint64:
    attacks = ZERO
    for d in (0, 2, 4, 6):
        ray = RAYS[d, sq]
        blockers = ray & occupied
        if blockers:
            first = lsb(blockers) if d < 4 else msb(blockers)
            ray ^= RAYS[d, first]
        attacks |= ray
    return attacks


@njit(cache=False)
def occupancy(s: np.ndarray, color: int) -> np.uint64:
    base = 6 * color
    return np.uint64(s[base] | s[base + 1] | s[base + 2] | s[base + 3] | s[base + 4] | s[base + 5])


@njit(cache=False)
def attackers_to(s: np.ndarray, sq: int, by_color: int, occupied: np.uint64) -> np.uint64:
    """Bitboard of `by_color`'s pieces attacking `sq` given `occupied`."""
    base = 6 * by_color
    them = 1 - by_color
    attackers = PAWN_ATTACKS[them, sq] & s[base + PAWN]
    attackers |= KNIGHT_ATTACKS[sq] & s[base + KNIGHT]
    attackers |= KING_ATTACKS[sq] & s[base + KING]
    diag = bishop_attacks(sq, occupied)
    attackers |= diag & (s[base + BISHOP] | s[base + QUEEN])
    line = rook_attacks(sq, occupied)
    attackers |= line & (s[base + ROOK] | s[base + QUEEN])
    return np.uint64(attackers)


@njit(cache=False)
def is_attacked(s: np.ndarray, sq: int, by_color: int) -> bool:
    occupied = occupancy(s, WHITE) | occupancy(s, BLACK)
    return bool(attackers_to(s, sq, by_color, occupied) != ZERO)


@njit(cache=False)
def king_square(s: np.ndarray, color: int) -> int:
    return lsb(s[6 * color + KING])


@njit(cache=False)
def in_check(s: np.ndarray) -> bool:
    stm = int(s[12])
    return is_attacked(s, king_square(s, stm), 1 - stm)


@njit(cache=False)
def piece_on(s: np.ndarray, sq: int) -> int:
    b = bit(sq)
    for p in range(12):
        if s[p] & b:
            return p
    return NO_PIECE


# ------------------------------------------------------------------------ move coding


@njit(cache=False)
def encode(frm: int, to: int, promo: int, flags: int) -> int:
    return frm | (to << 6) | (promo << 12) | (flags << 16)


@njit(cache=False)
def move_from(m: int) -> int:
    return m & 63


@njit(cache=False)
def move_to(m: int) -> int:
    return (m >> 6) & 63


@njit(cache=False)
def move_promo(m: int) -> int:
    return (m >> 12) & 7


@njit(cache=False)
def move_flags(m: int) -> int:
    return (m >> 16) & 15


# ------------------------------------------------------------------- move generation


@njit(cache=False)
def generate_pseudo(s: np.ndarray, out: np.ndarray, captures_only: bool) -> int:
    """Pseudo-legal moves for the side to move into `out`; returns the count. Castling
    is generated fully legal (rights, empty squares, not through or out of check);
    everything else is legal except for leaving one's own king in check, which make +
    in_check + unmake filters."""
    n = 0
    stm = int(s[12])
    them = 1 - stm
    base = 6 * stm
    own = occupancy(s, stm)
    enemy = occupancy(s, them)
    occupied = own | enemy
    ep = int(s[14])

    # pawns
    pawns = s[base + PAWN]
    if stm == WHITE:
        push_one = (pawns << np.uint64(8)) & ~occupied
        push_two = ((push_one & (RANK_2 << np.uint64(8))) << np.uint64(8)) & ~occupied
        promo_rank = RANK_8
        fwd = 8
    else:
        push_one = (pawns >> np.uint64(8)) & ~occupied
        push_two = ((push_one & (RANK_7 >> np.uint64(8))) >> np.uint64(8)) & ~occupied
        promo_rank = RANK_1
        fwd = -8
    if not captures_only:
        b = push_one & ~promo_rank
        while b:
            to = lsb(b)
            b &= b - ONE
            out[n] = encode(to - fwd, to, 0, 0)
            n += 1
        b = push_two
        while b:
            to = lsb(b)
            b &= b - ONE
            out[n] = encode(to - 2 * fwd, to, 0, FLAG_DOUBLE)
            n += 1
    # Quiet promotions count as quiet moves here, matching python-chess's
    # generate_legal_captures (the search's quiescence searches captures only).
    if not captures_only:
        b = push_one & promo_rank
        while b:
            to = lsb(b)
            b &= b - ONE
            for promo in (QUEEN, ROOK, BISHOP, KNIGHT):
                out[n] = encode(to - fwd, to, promo, 0)
                n += 1
    p = pawns
    while p:
        frm = lsb(p)
        p &= p - ONE
        targets = PAWN_ATTACKS[stm, frm] & enemy
        while targets:
            to = lsb(targets)
            targets &= targets - ONE
            if bit(to) & promo_rank:
                for promo in (QUEEN, ROOK, BISHOP, KNIGHT):
                    out[n] = encode(frm, to, promo, FLAG_CAPTURE)
                    n += 1
            else:
                out[n] = encode(frm, to, 0, FLAG_CAPTURE)
                n += 1
        if ep != NO_SQUARE and (PAWN_ATTACKS[stm, frm] & bit(ep)):
            out[n] = encode(frm, ep, 0, FLAG_CAPTURE | FLAG_EP)
            n += 1

    # knights
    b = s[base + KNIGHT]
    while b:
        frm = lsb(b)
        b &= b - ONE
        targets = KNIGHT_ATTACKS[frm] & ~own
        if captures_only:
            targets &= enemy
        while targets:
            to = lsb(targets)
            targets &= targets - ONE
            out[n] = encode(frm, to, 0, FLAG_CAPTURE if (bit(to) & enemy) else 0)
            n += 1

    # bishops and queens (diagonals)
    b = s[base + BISHOP] | s[base + QUEEN]
    while b:
        frm = lsb(b)
        b &= b - ONE
        targets = bishop_attacks(frm, occupied) & ~own
        if captures_only:
            targets &= enemy
        while targets:
            to = lsb(targets)
            targets &= targets - ONE
            out[n] = encode(frm, to, 0, FLAG_CAPTURE if (bit(to) & enemy) else 0)
            n += 1

    # rooks and queens (lines)
    b = s[base + ROOK] | s[base + QUEEN]
    while b:
        frm = lsb(b)
        b &= b - ONE
        targets = rook_attacks(frm, occupied) & ~own
        if captures_only:
            targets &= enemy
        while targets:
            to = lsb(targets)
            targets &= targets - ONE
            out[n] = encode(frm, to, 0, FLAG_CAPTURE if (bit(to) & enemy) else 0)
            n += 1

    # king
    ksq = king_square(s, stm)
    targets = KING_ATTACKS[ksq] & ~own
    if captures_only:
        targets &= enemy
    while targets:
        to = lsb(targets)
        targets &= targets - ONE
        out[n] = encode(ksq, to, 0, FLAG_CAPTURE if (bit(to) & enemy) else 0)
        n += 1

    # castling
    if not captures_only:
        rights = int(s[13])
        for i in range(2):
            idx = 2 * stm + i
            if rights & (1 << idx) == 0:
                continue
            if CASTLE_EMPTY[idx] & occupied:
                continue
            if bit(CASTLE_ROOK_FROM[idx]) & s[base + ROOK] == ZERO:
                continue
            if is_attacked(s, CASTLE_KING_FROM[idx], them):
                continue
            if is_attacked(s, CASTLE_SAFE_A[idx], them):
                continue
            if is_attacked(s, CASTLE_SAFE_B[idx], them):
                continue
            out[n] = encode(CASTLE_KING_FROM[idx], CASTLE_KING_TO[idx], 0, FLAG_CASTLE)
            n += 1
    return n


# ------------------------------------------------------------------------ make/unmake


@njit(cache=False)
def make(s: np.ndarray, undo: np.ndarray, m: int) -> None:
    stm = int(s[12])
    them = 1 - stm
    base = 6 * stm
    frm = move_from(m)
    to = move_to(m)
    promo = move_promo(m)
    flags = move_flags(m)
    depth = int(s[18])
    key = s[17]

    moving = NO_PIECE
    for p in range(base, base + 6):
        if s[p] & bit(frm):
            moving = p
            break

    captured = NO_PIECE
    cap_sq = to
    if flags & FLAG_EP:
        cap_sq = to - 8 if stm == WHITE else to + 8
        captured = 6 * them + PAWN
    elif flags & FLAG_CAPTURE:
        for p in range(6 * them, 6 * them + 6):
            if s[p] & bit(to):
                captured = p
                break

    undo[depth, 0] = np.uint64(captured)
    undo[depth, 1] = s[13]
    undo[depth, 2] = s[14]
    undo[depth, 3] = s[15]
    undo[depth, 4] = key
    undo[depth, 5] = np.uint64(m)
    s[18] = np.uint64(depth + 1)

    # remove captured piece
    if captured != NO_PIECE:
        s[captured] ^= bit(cap_sq)
        key ^= Z_PIECE[captured, cap_sq]

    # move the piece (with promotion)
    s[moving] ^= bit(frm)
    key ^= Z_PIECE[moving, frm]
    placed = base + promo if promo else moving
    s[placed] |= bit(to)
    key ^= Z_PIECE[placed, to]

    # castling rook
    if flags & FLAG_CASTLE:
        for idx in range(4):
            if CASTLE_KING_TO[idx] == to and CASTLE_KING_FROM[idx] == frm:
                rf = CASTLE_ROOK_FROM[idx]
                rt = CASTLE_ROOK_TO[idx]
                s[base + ROOK] ^= bit(rf) | bit(rt)
                key ^= Z_PIECE[base + ROOK, rf] ^ Z_PIECE[base + ROOK, rt]

    # castling rights
    rights = int(s[13])
    key ^= Z_CASTLE[rights]
    rights &= RIGHTS_MASK[frm] & RIGHTS_MASK[to]
    key ^= Z_CASTLE[rights]
    s[13] = np.uint64(rights)

    # en passant square
    if flags & FLAG_DOUBLE:
        s[14] = np.uint64((frm + to) // 2)
    else:
        s[14] = np.uint64(NO_SQUARE)

    # clocks
    if moving == base + PAWN or captured != NO_PIECE:
        s[15] = ZERO
    else:
        s[15] = s[15] + ONE
    if stm == BLACK:
        s[16] = s[16] + ONE

    s[12] = np.uint64(them)
    key ^= Z_SIDE
    s[17] = key


@njit(cache=False)
def unmake(s: np.ndarray, undo: np.ndarray) -> None:
    depth = int(s[18]) - 1
    s[18] = np.uint64(depth)
    m = int(undo[depth, 5])
    captured = int(undo[depth, 0])
    them = int(s[12])
    stm = 1 - them
    base = 6 * stm
    frm = move_from(m)
    to = move_to(m)
    promo = move_promo(m)
    flags = move_flags(m)

    if promo:
        s[base + promo] ^= bit(to)
        s[base + PAWN] |= bit(frm)
    else:
        for p in range(base, base + 6):
            if s[p] & bit(to):
                s[p] ^= bit(to)
                s[p] |= bit(frm)
                break

    if flags & FLAG_CASTLE:
        for idx in range(4):
            if CASTLE_KING_TO[idx] == to and CASTLE_KING_FROM[idx] == frm:
                s[base + ROOK] ^= bit(CASTLE_ROOK_FROM[idx]) | bit(CASTLE_ROOK_TO[idx])

    if captured != NO_PIECE:
        cap_sq = to
        if flags & FLAG_EP:
            cap_sq = to - 8 if stm == WHITE else to + 8
        s[captured] |= bit(cap_sq)

    s[13] = undo[depth, 1]
    s[14] = undo[depth, 2]
    s[15] = undo[depth, 3]
    s[17] = undo[depth, 4]
    if stm == BLACK:
        s[16] = s[16] - ONE
    s[12] = np.uint64(stm)


@njit(cache=False)
def generate_legal(s: np.ndarray, undo: np.ndarray, out: np.ndarray, captures_only: bool) -> int:
    """Legal moves into `out`; returns the count. Uses make/in-check/unmake, which is
    simple and exactly right for pins, en passant discoveries and king moves alike."""
    scratch = np.empty(MAX_MOVES, dtype=np.int64)
    n = generate_pseudo(s, scratch, captures_only)
    stm = int(s[12])
    k = 0
    for i in range(n):
        m = scratch[i]
        make(s, undo, m)
        if not is_attacked(s, king_square(s, stm), 1 - stm):
            out[k] = m
            k += 1
        unmake(s, undo)
    return k


@njit(cache=False)
def is_pseudo_legal(s: np.ndarray, m: int) -> bool:
    """Would generate_pseudo produce this exact move (same from, to, promotion and
    flags) for the side to move? Used to trust a transposition-table move before the
    move list is generated; is_legal then settles king safety."""
    stm = int(s[12])
    them = 1 - stm
    base = 6 * stm
    frm = move_from(m)
    to = move_to(m)
    promo = move_promo(m)
    flags = move_flags(m)
    if frm == to or frm < 0 or frm > 63 or to < 0 or to > 63:
        return False
    if encode(frm, to, promo, flags) != m:
        return False  # stray bits: not a move the generator could have produced
    piece = piece_on(s, frm)
    if piece == NO_PIECE or piece // 6 != stm:
        return False
    kind = piece % 6
    own = occupancy(s, stm)
    enemy = occupancy(s, them)
    occupied = own | enemy
    to_bit = bit(to)
    if to_bit & own:
        return False
    is_enemy = (to_bit & enemy) != ZERO
    if flags & FLAG_CASTLE:
        if kind != KING:
            return False
        rights = int(s[13])
        for i in range(2):
            idx = 2 * stm + i
            if CASTLE_KING_FROM[idx] != frm or CASTLE_KING_TO[idx] != to:
                continue
            if rights & (1 << idx) == 0 or (CASTLE_EMPTY[idx] & occupied):
                return False
            if bit(CASTLE_ROOK_FROM[idx]) & s[base + ROOK] == ZERO:
                return False
            if is_attacked(s, CASTLE_KING_FROM[idx], them):
                return False
            if is_attacked(s, CASTLE_SAFE_A[idx], them) or is_attacked(s, CASTLE_SAFE_B[idx], them):
                return False
            return promo == 0 and flags == FLAG_CASTLE
        return False
    if kind == PAWN:
        fwd = 8 if stm == WHITE else -8
        promo_rank = RANK_8 if stm == WHITE else RANK_1
        on_promo = (to_bit & promo_rank) != ZERO
        if on_promo != (promo != 0):
            return False
        if promo != 0 and (promo < KNIGHT or promo > QUEEN):
            return False
        if flags & FLAG_EP:
            ep = int(s[14])
            return (
                ep != NO_SQUARE and to == ep and flags == (FLAG_CAPTURE | FLAG_EP) and promo == 0
                and (PAWN_ATTACKS[stm, frm] & to_bit) != ZERO
            )
        if flags & FLAG_CAPTURE:
            return (
                is_enemy
                and (PAWN_ATTACKS[stm, frm] & to_bit) != ZERO
                and (flags & ~FLAG_CAPTURE) == 0
            )
        if to == frm + fwd:
            return not (to_bit & occupied) and flags == 0
        if flags == FLAG_DOUBLE and to == frm + 2 * fwd:
            start_rank = RANK_2 if stm == WHITE else RANK_7
            return (
                (bit(frm) & start_rank) != ZERO
                and not (bit(frm + fwd) & occupied)
                and not (to_bit & occupied)
            )
        return False
    # pieces: flags must be exactly capture-or-not, no promotion
    if promo != 0 or (flags & ~FLAG_CAPTURE) != 0 or ((flags & FLAG_CAPTURE) != 0) != is_enemy:
        return False
    if kind == KNIGHT:
        return bool((KNIGHT_ATTACKS[frm] & to_bit) != ZERO)
    if kind == KING:
        return bool((KING_ATTACKS[frm] & to_bit) != ZERO)
    if kind == BISHOP:
        return bool((bishop_attacks(frm, occupied) & to_bit) != ZERO)
    if kind == ROOK:
        return bool((rook_attacks(frm, occupied) & to_bit) != ZERO)
    return bool(((bishop_attacks(frm, occupied) | rook_attacks(frm, occupied)) & to_bit) != ZERO)


@njit(cache=False)
def is_legal(s: np.ndarray, undo: np.ndarray, m: int) -> bool:
    stm = int(s[12])
    make(s, undo, m)
    ok = not is_attacked(s, king_square(s, stm), 1 - stm)
    unmake(s, undo)
    return ok


@njit(cache=False)
def gives_check(s: np.ndarray, undo: np.ndarray, m: int) -> bool:
    make(s, undo, m)
    result = in_check(s)
    unmake(s, undo)
    return result


@njit(cache=False)
def has_legal_ep(s: np.ndarray, undo: np.ndarray) -> bool:
    ep = int(s[14])
    if ep == NO_SQUARE:
        return False
    stm = int(s[12])
    pawns = s[6 * stm + PAWN] & PAWN_ATTACKS[1 - stm, ep]
    while pawns:
        frm = lsb(pawns)
        pawns &= pawns - ONE
        if is_legal(s, undo, encode(frm, ep, 0, FLAG_CAPTURE | FLAG_EP)):
            return True
    return False


@njit(cache=False)
def transposition_key(s: np.ndarray, undo: np.ndarray) -> np.uint64:
    """Zobrist key with python-chess's semantics: the en-passant square counts only when
    an en-passant capture is actually legal, so positions that differ only by an
    unusable ep square hash the same (and repeat)."""
    key = s[17]
    if has_legal_ep(s, undo):
        key ^= Z_EP[int(s[14]) % 8]
    return np.uint64(key)


@njit(cache=False)
def perft(s: np.ndarray, undo: np.ndarray, depth: int) -> int:
    if depth == 0:
        return 1
    moves = np.empty(MAX_MOVES, dtype=np.int64)
    n = generate_legal(s, undo, moves, False)
    if depth == 1:
        return n
    total = 0
    for i in range(n):
        make(s, undo, moves[i])
        total += perft(s, undo, depth - 1)
        unmake(s, undo)
    return total


@njit(cache=False)
def compute_key(s: np.ndarray) -> np.uint64:
    """Full recomputation of s[17] from scratch (used after FEN parsing and by tests)."""
    key = ZERO
    for p in range(12):
        b = s[p]
        while b:
            sq = lsb(b)
            b &= b - ONE
            key ^= Z_PIECE[p, sq]
    if int(s[12]) == BLACK:
        key ^= Z_SIDE
    key ^= Z_CASTLE[int(s[13])]
    return np.uint64(key)


NULL_MOVE = -1


@njit(cache=False)
def make_null(s: np.ndarray, undo: np.ndarray) -> None:
    """Pass the move: flip the side, drop the en-passant square, bump the halfmove clock.
    Recorded on the undo stack like any move so unmake_null restores it exactly."""
    depth = int(s[18])
    undo[depth, 0] = np.uint64(NO_PIECE)
    undo[depth, 1] = s[13]
    undo[depth, 2] = s[14]
    undo[depth, 3] = s[15]
    undo[depth, 4] = s[17]
    undo[depth, 5] = np.uint64(0)
    s[18] = np.uint64(depth + 1)
    s[14] = np.uint64(NO_SQUARE)
    s[15] = s[15] + ONE
    s[12] = np.uint64(1 - int(s[12]))
    s[17] = s[17] ^ Z_SIDE


@njit(cache=False)
def unmake_null(s: np.ndarray, undo: np.ndarray) -> None:
    depth = int(s[18]) - 1
    s[18] = np.uint64(depth)
    s[13] = undo[depth, 1]
    s[14] = undo[depth, 2]
    s[15] = undo[depth, 3]
    s[17] = undo[depth, 4]
    s[12] = np.uint64(1 - int(s[12]))


@njit(cache=False)
def last_was_null(s: np.ndarray, undo: np.ndarray) -> bool:
    depth = int(s[18])
    if depth == 0:
        return False
    return bool(undo[depth - 1, 5] == np.uint64(0) and undo[depth - 1, 0] == np.uint64(NO_PIECE))


@njit(cache=False)
def non_pawn_material(s: np.ndarray, color: int) -> int:
    base = 6 * color
    return 320 * popcount(s[base + KNIGHT]) + 330 * popcount(s[base + BISHOP]) + \
        500 * popcount(s[base + ROOK]) + 900 * popcount(s[base + QUEEN])


@njit(cache=False)
def piece_count(s: np.ndarray) -> int:
    return popcount(occupancy(s, WHITE) | occupancy(s, BLACK))
