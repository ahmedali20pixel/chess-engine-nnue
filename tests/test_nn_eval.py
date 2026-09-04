"""engine/nn_eval.py re-implements the exported network's forward pass in numba from the
piece bitboards. It must reproduce the ONNX graph's output -- the model the team
trained and validated -- to within floating-point noise on every kind of position, or
the "same model, faster" claim is false. This pins it against onnxruntime on a random
walk (promotions, castling states, en passant, bare kings all occur)."""

import random
import unittest
from pathlib import Path

import chess
import numpy as np
import onnxruntime as ort

from engine.features import encode_features
from engine.nn_eval import network_white_score

ONNX_PATH = Path(__file__).resolve().parent.parent / "weights" / "eval.onnx"
TOLERANCE_CP = 0.01


class NumbaForwardMatchesOnnx(unittest.TestCase):
    def test_random_walk(self) -> None:
        session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        rng = random.Random(11)
        board = chess.Board()
        worst = 0.0
        for _ in range(3000):
            if board.is_game_over():
                board = chess.Board()
            board.push(rng.choice(list(board.legal_moves)))
            features = encode_features(board)
            (output,) = session.run(None, {name: features.reshape(1, -1)})
            score, material = network_white_score(board)
            worst = max(worst, abs(score - float(output[0, 0])))
            self.assertAlmostEqual(material, float(features[769]) * 1000.0, places=3)
        self.assertLess(worst, TOLERANCE_CP, f"numba forward drifted from ONNX by {worst} cp")

    def test_start_position_is_near_zero(self) -> None:
        score, material = network_white_score(chess.Board())
        self.assertEqual(material, 0.0)
        self.assertLess(abs(score), 200.0)
        self.assertEqual(np.float32(score).dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
