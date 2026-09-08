"""The opening book: every entry legal in its position, lookups exact, misses clean."""

from __future__ import annotations

import unittest

import chess

from engine_bb import book


class OpeningBook(unittest.TestCase):
    def test_entries_are_legal(self) -> None:
        if not book.BOOK:
            self.skipTest("no book shipped")
        for key, uci in book.BOOK.items():
            board = chess.Board(key + " 0 1")
            self.assertIn(chess.Move.from_uci(uci), board.legal_moves, key)

    def test_lookup_ignores_move_counters(self) -> None:
        if not book.BOOK:
            self.skipTest("no book shipped")
        key, uci = next(iter(book.BOOK.items()))
        self.assertEqual(book.lookup(key + " 7 31"), uci)

    def test_miss_returns_none(self) -> None:
        self.assertIsNone(book.lookup("8/8/8/3k4/8/8/4Q3/4K3 w - - 0 1"))

    def test_illegal_entry_is_ignored(self) -> None:
        original = dict(book.BOOK)
        try:
            book.BOOK.clear()
            book.BOOK["8/8/8/3k4/8/8/4Q3/4K3 w - -"] = "e2e9"
            self.assertIsNone(book.lookup("8/8/8/3k4/8/8/4Q3/4K3 w - - 0 1"))
        finally:
            book.BOOK.clear()
            book.BOOK.update(original)


if __name__ == "__main__":
    unittest.main()
