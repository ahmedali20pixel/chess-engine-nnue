"""The runtime (numba, from bitboards) and training (Python, python-chess) versions of
the handcrafted eval inputs must agree integer for integer on every position, or the
extended network would be fed something it was never trained on."""

import random
import unittest

import chess
import numpy as np

from bitboard.position import Position
from engine.features_ext import EXTRA_COUNT, extra_features
from engine_bb.features_nb import extra_features as extra_features_nb


class ExtendedFeaturesMatch(unittest.TestCase):
    def test_random_walk(self) -> None:
        rng = random.Random(23)
        board = chess.Board()
        out = np.zeros(EXTRA_COUNT, dtype=np.int64)
        checked = 0
        for _ in range(3000):
            if board.is_game_over():
                board = chess.Board()
            board.push(rng.choice(list(board.legal_moves)))
            position = Position(board.fen())
            extra_features_nb(position.state, out)
            self.assertEqual(out.tolist(), extra_features(board), board.fen())
            checked += 1
        self.assertGreater(checked, 2500)

    def test_known_values(self) -> None:
        board = chess.Board()
        self.assertEqual(extra_features(board), [3, 0, 0, 0, 20, 1, 3, 0, 0, 0, 20, 1])
        board = chess.Board("8/8/8/8/8/8/4P3/4K2k w - - 0 1")
        # white: shelter 1 (e2 in front of e1), open files 2 (d, f), 1 passed pawn on
        # rank 1 (index 1), mobility (king 4 + pawn 2 = 6), no castling.
        self.assertEqual(extra_features(board)[:6], [1, 2, 1, 1, 6, 0])


if __name__ == "__main__":
    unittest.main()
