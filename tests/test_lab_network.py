"""A lab network (weights/eval_lab_weights.npz, base 770-input layout) must evaluate
identically through the accumulator path and an independent dense numpy
re-implementation read straight from the npz -- catching any layout mistake (row
order, transposition, bias placement) before such a net can ship. Skipped when no lab
network is present."""

import random
import unittest
from pathlib import Path

import chess
import numpy as np

from bitboard.position import Position
from engine.features import encode_features
from engine_bb import accumulator
from engine_bb.accumulator import forward_from_accumulator

LAB = Path(__file__).resolve().parent.parent / "weights" / "eval_lab_weights.npz"


@unittest.skipUnless(LAB.exists(), "no lab network shipped")
class LabNetworkLayout(unittest.TestCase):
    def test_accumulator_matches_dense(self) -> None:
        raw = np.load(LAB)
        w1t, b1, w2 = raw["w1t"], raw["b1"], raw["w2"]
        b2, w3, b3 = raw["b2"], raw["w3"], float(raw["b3"])
        cap = float(raw["cap"]) if "cap" in raw else 200.0
        # Two-view (mover-relative) nets: the runtime keeps both views in one array
        # twice the hidden size and evaluates the mover's view; the dense reference
        # sees the mirrored board when Black is to move and flips the sign back.
        two_views = bool(int(raw["perspective"])) if "perspective" in raw else False
        acc = np.zeros(w1t.shape[1] * (2 if two_views else 1), dtype=np.float64)
        rng = random.Random(31)
        board = chess.Board()
        worst = 0.0
        for _ in range(1500):
            if board.is_game_over():
                board = chess.Board()
            board.push(rng.choice(list(board.legal_moves)))
            view = board.mirror() if two_views and board.turn == chess.BLACK else board
            x = encode_features(view).astype(np.float64)
            hidden = np.maximum(0.0, x @ w1t.astype(np.float64) + b1)
            dense = float(w3 @ np.maximum(0.0, w2 @ hidden + b2) + b3)
            material = float(x[769]) * 1000.0
            expected = material + cap * np.tanh(dense)
            if two_views and board.turn == chess.BLACK:
                expected = -expected
            position = Position(board.fen())
            accumulator.refresh(position.state, w1t, b1, acc)
            got, _ = forward_from_accumulator(position.state, acc, w1t, w2, b2, w3, b3, cap)
            worst = max(worst, abs(got - expected))
        self.assertLess(worst, 0.05, f"layout drift {worst} cp")


if __name__ == "__main__":
    unittest.main()
