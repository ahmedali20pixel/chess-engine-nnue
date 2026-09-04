"""The feature encoder is shared by training and the runtime, so any change to it must
stay bit-identical to what the shipped network was trained on. This pins the encoder
against a plain-Python reference (the original implementation) over a random walk of
positions, including promotions, castling and en-passant states.
"""

import random
import unittest

import chess
import numpy as np

from engine.features import (
    FEATURE_COUNT,
    MATERIAL_INDEX,
    MATERIAL_SCALE,
    SIDE_TO_MOVE_INDEX,
    encode_features,
)

_PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
_PLANE = {
    (piece_type, color): color_index * 6 + type_index
    for color_index, color in enumerate((chess.WHITE, chess.BLACK))
    for type_index, piece_type in enumerate(_PIECE_TYPES)
}
_VALUE = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}


def reference_encode(board: chess.Board) -> np.ndarray:
    features = np.zeros(FEATURE_COUNT, dtype=np.float32)
    material = 0
    for square, piece in board.piece_map().items():
        features[_PLANE[(piece.piece_type, piece.color)] * 64 + square] = 1.0
        value = _VALUE[piece.piece_type]
        material += value if piece.color == chess.WHITE else -value
    features[SIDE_TO_MOVE_INDEX] = 1.0 if board.turn == chess.WHITE else 0.0
    features[MATERIAL_INDEX] = material / MATERIAL_SCALE
    return features


class FeatureEncoderMatchesReference(unittest.TestCase):
    def test_random_walk_positions(self) -> None:
        rng = random.Random(7)
        board = chess.Board()
        for _ in range(4000):
            if board.is_game_over():
                board = chess.Board()
            board.push(rng.choice(list(board.legal_moves)))
            self.assertTrue(
                np.array_equal(encode_features(board), reference_encode(board)), board.fen()
            )

    def test_start_and_empty_material(self) -> None:
        start = encode_features(chess.Board())
        self.assertEqual(start.shape, (FEATURE_COUNT,))
        self.assertEqual(start.dtype, np.float32)
        self.assertEqual(float(start[MATERIAL_INDEX]), 0.0)
        self.assertEqual(float(start[SIDE_TO_MOVE_INDEX]), 1.0)


if __name__ == "__main__":
    unittest.main()
