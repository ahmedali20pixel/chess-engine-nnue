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
        # King-bucketed nets: the piece-square rows are replicated per mover-king
        # bucket (trainer king_bucket mapping) and the first-layer bias travels as the
        # table's last row; the dense reference builds the same sparse input.
        buckets = int(raw["king_buckets"]) if "king_buckets" in raw else 1
        rows = buckets * 768
        acc = np.zeros(w1t.shape[1] * (2 if two_views else 1), dtype=np.float64)

        def bucket(square: int) -> int:
            file, rank = square % 8, square // 8
            if buckets == 1:
                return 0
            if buckets == 4:
                return (1 if file >= 4 else 0) * 2 + (1 if rank <= 1 else 0)
            if buckets == 8:
                return (file // 2) * 2 + (1 if rank <= 1 else 0)
            return (file // 2) * 4 + min(rank, 3)
        rng = random.Random(31)
        board = chess.Board()
        worst = 0.0
        for _ in range(1500):
            if board.is_game_over():
                board = chess.Board()
            board.push(rng.choice(list(board.legal_moves)))
            view = board.mirror() if two_views and board.turn == chess.BLACK else board
            x = encode_features(view).astype(np.float64)
            if buckets > 1:
                king = view.king(chess.WHITE)
                assert king is not None
                base = bucket(king) * 768
                sparse = np.zeros(rows + 3)
                sparse[base : base + 768] = x[:768]
                sparse[rows] = x[768]
                sparse[rows + 1] = x[769]
                sparse[rows + 2] = 1.0  # the bias row
                hidden = np.maximum(0.0, sparse @ w1t.astype(np.float64))
            else:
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
