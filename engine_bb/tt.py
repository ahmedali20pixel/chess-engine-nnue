"""Transposition table over the bitboard core's Zobrist keys (ints). Same shape and
policy as engine/tt.py: a dict capped at MAX_ENTRIES, cleared when full, kept across
moves within a game. Entries: (depth, score, bound flag, best move as an int, or 0)."""

EXACT = 0
LOWER = 1  # fail-high: the true score is at least this
UPPER = 2  # fail-low: the true score is at most this

Entry = tuple[int, int, int, int]

# Measured on V7 with pondering: ~0.5 KB per entry all-in; ~50k new entries per move
# when the opponent thinks for 5s. 1M entries keeps the worst case near 0.6 GB.
MAX_ENTRIES = 1_000_000


class TranspositionTable:
    def __init__(self) -> None:
        self._table: dict[int, Entry] = {}

    def get(self, key: int) -> Entry | None:
        return self._table.get(key)

    def store(self, key: int, entry: Entry) -> None:
        if len(self._table) >= MAX_ENTRIES:
            self._table.clear()
        self._table[key] = entry

    def __len__(self) -> int:
        return len(self._table)
