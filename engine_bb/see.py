"""Static exchange evaluation on the bitboard state, compiled with numba: the net
material outcome of a capture if both sides keep recapturing on the target square with
their least valuable attacker while it pays. Standard swap-list algorithm with x-ray
discovery through the moved piece (attackers are recomputed against the shrinking
occupancy). Same values as engine/see.py (pins ignored, king = 20000); the search
uses it exactly as before: capture ordering, and skipping losing captures in
quiescence."""

from __future__ import annotations

import numpy as np
from numba import njit

from bitboard import core

_VALUES = np.array([100, 320, 330, 500, 900, 20000], dtype=np.int64)


@njit(cache=False)
def _least_valuable(s: np.ndarray, attackers: np.uint64, color: int) -> tuple[int, int]:
    """(square, piece type) of the least valuable attacker in `attackers` for `color`."""
    base = 6 * color
    for piece_type in range(6):
        subset = attackers & s[base + piece_type]
        if subset:
            return core.lsb(subset), piece_type
    return -1, -1


@njit(cache=False)
def see(s: np.ndarray, m: int) -> int:
    """Positive: the side making `m` comes out ahead in the resulting exchange."""
    frm = core.move_from(m)
    to = core.move_to(m)
    flags = core.move_flags(m)
    stm = int(s[12])
    attacker_type = core.piece_on(s, frm) % 6

    if flags & core.FLAG_EP:
        victim_value = 100
    else:
        victim = core.piece_on(s, to)
        victim_value = _VALUES[victim % 6] if victim != core.NO_PIECE else 0

    gains = np.empty(32, dtype=np.int64)
    n = 0
    gains[n] = victim_value
    n += 1

    occupied = core.occupancy(s, core.WHITE) | core.occupancy(s, core.BLACK)
    occupied ^= core.bit(frm)
    if flags & core.FLAG_EP:
        occupied ^= core.bit(to - 8 if stm == core.WHITE else to + 8)
    color = 1 - stm
    attacker_value = _VALUES[attacker_type]
    while True:
        attackers = core.attackers_to(s, to, color, occupied) & occupied
        if attackers == core.ZERO:
            break
        sq, piece_type = _least_valuable(s, attackers, color)
        if sq < 0 or n >= 32:
            break
        gains[n] = attacker_value
        n += 1
        attacker_value = _VALUES[piece_type]
        occupied ^= core.bit(sq)
        color = 1 - color

    value = gains[n - 1]
    for i in range(n - 2, -1, -1):
        value = gains[i] - max(0, value)
    return int(value)
