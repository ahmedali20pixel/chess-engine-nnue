"""Transposition table: a dict keyed on python-chess's own transposition key, capped so a
long game can't grow it past the 2 GB budget. Kept across moves within a game -- a real
gain, per docs/IDEAS.md -- but bounded rather than left to grow without limit.
"""

from collections.abc import Hashable

import chess

from engine.ordering import MoveKey

EXACT = 0
LOWER = 1  # fail-high: the true score is at least this
UPPER = 2  # fail-low: the true score is at most this

# depth searched, score, bound type, best move found (for move ordering next time)
Entry = tuple[int, int, int, MoveKey | None]

# Measured on V7 with pondering: ~0.5 KB per entry all-in (dict slot + tuple + key), and
# the table grows ~50k entries per move when the opponent thinks for 5s. 1M entries is
# ~0.6 GB peak on top of the ~130 MB the process starts with, comfortably inside the
# platform's 2 GB; 2M would have been ~1.2 GB, too close for a limit that ends the game.
MAX_ENTRIES = 1_000_000


class TranspositionTable:
    def __init__(self) -> None:
        self._table: dict[Hashable, Entry] = {}

    def get(self, key: Hashable) -> Entry | None:
        return self._table.get(key)

    def store(self, key: Hashable, entry: Entry) -> None:
        if len(self._table) >= MAX_ENTRIES:
            self._table.clear()
        self._table[key] = entry


def key_of(board: chess.Board) -> Hashable:
    return board._transposition_key()
