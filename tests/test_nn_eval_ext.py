"""The extended network's numba forward pass (accumulator + handcrafted inputs) must
reproduce the exported ONNX graph fed the Python-encoded 782-vector, to floating-point
noise, on random positions. Skipped until a model has been trained."""

import random
import unittest
from pathlib import Path

import chess
import numpy as np

from bitboard.position import Position
from engine.features_ext import encode_features_extended
from engine_bb import accumulator, nn_eval_ext

ONNX_PATH = Path(__file__).resolve().parent.parent / "data" / "eval_lab" / "eval_ext.onnx"


@unittest.skipUnless(nn_eval_ext.available() and ONNX_PATH.exists(), "no extended model yet")
class ExtendedForwardMatchesOnnx(unittest.TestCase):
    def test_random_walk(self) -> None:
        import onnxruntime as ort

        session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
        name = session.get_inputs()[0].name
        w1t, b1, w2, b2, w3, b3, cap = nn_eval_ext.load_weights()
        acc = np.zeros(accumulator.HIDDEN, dtype=np.float64)
        extra = np.zeros(12, dtype=np.int64)
        rng = random.Random(29)
        board = chess.Board()
        worst = 0.0
        for _ in range(2000):
            if board.is_game_over():
                board = chess.Board()
            board.push(rng.choice(list(board.legal_moves)))
            position = Position(board.fen())
            accumulator.refresh(position.state, w1t, b1, acc)
            score, _ = nn_eval_ext.forward_ext(position.state, acc, extra, w1t, w2, b2, w3, b3, cap)
            (out,) = session.run(None, {name: encode_features_extended(board).reshape(1, -1)})
            worst = max(worst, abs(score - float(out[0, 0])))
        self.assertLess(worst, 0.05, f"drift {worst} cp")


if __name__ == "__main__":
    unittest.main()
