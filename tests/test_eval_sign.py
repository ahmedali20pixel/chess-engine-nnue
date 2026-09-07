"""The shipped network must never let its positional correction overturn a clear
material deficit. The correction band (cap) is what keeps this true, and widening it
to give the eval more positional range is exactly the change that could break it, so
every lab network is checked here on lopsided positions with no compensation: the
mover's static eval must carry the material sign, through the same accumulator path
the search uses. Skipped when no lab network is present."""

import json
import unittest
from pathlib import Path

import numpy as np

from bitboard.position import Position
from engine_bb import accumulator
from engine_bb.accumulator import forward_from_accumulator

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / "weights" / "eval_lab_weights.npz"
SAMPLE = ROOT / "analysis" / "data" / "lopsided_sample.json"

# (fen, side-to-move's material balance in cp, name); the eval is mover-relative.
LOPSIDED = [
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR w Kkq - 0 1", -500, "rook down, white to move"),
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/1NBQKBNR b Kkq - 0 1", +500, "rook up, black to move"),
    ("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1", -900, "queen down, black to move"),
    ("rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", +900, "queen up, white to move"),
    ("r1bqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", +320, "knight up, white to move"),
    ("r1bqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1", -320, "knight down, black"),
    ("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1", +500, "KR v K, white to move"),
    ("4k3/8/8/8/8/8/8/R3K3 b Q - 0 1", -500, "KR v K, black to move"),
]


@unittest.skipUnless(LAB.exists(), "no lab network shipped")
class EvalKeepsMaterialSign(unittest.TestCase):
    def test_lopsided_positions_keep_the_sign(self) -> None:
        raw = np.load(LAB)
        w1t, b1, w2 = raw["w1t"], raw["b1"], raw["w2"]
        b2, w3, b3 = raw["b2"], raw["w3"], float(raw["b3"])
        cap = float(raw["cap"]) if "cap" in raw else 200.0
        two_views = bool(int(raw["perspective"])) if "perspective" in raw else False
        acc = np.zeros(w1t.shape[1] * (2 if two_views else 1), dtype=np.float64)
        for fen, balance, name in LOPSIDED:
            position = Position(fen)
            accumulator.refresh(position.state, w1t, b1, acc)
            white_score, _ = forward_from_accumulator(
                position.state, acc, w1t, w2, b2, w3, b3, cap
            )
            mover = white_score if position.state[12] == 0 else -white_score
            with self.subTest(case=name):
                # The sign and at least a fifth of the material deficit must survive
                # the correction. These start-position edits are out of distribution
                # (no development, no compensation) and every net pulls them toward
                # equality: the cap-200 V9.9 net keeps 27% on "knight down at the
                # start", the cap-500 net 21%. The statistical test below, on real
                # positions, is the guard that carries weight; this one only catches
                # a net that has lost the material sign outright.
                if balance < 0:
                    self.assertLess(mover, balance / 5, f"{name}: eval {mover:.0f}")
                else:
                    self.assertGreater(mover, balance / 5, f"{name}: eval {mover:.0f}")

    def test_lopsided_sample_keeps_the_oracle_sign(self) -> None:
        """3,000 real positions with |material| >= 300 and |oracle| >= 150 (fixed
        sample from the Lichess eval set). Material alone agrees with the oracle's
        sign on 85.7% of them (the rest are compensated sacrifices), and so does the
        cap-200 V9.9 net; a wider correction band must not fall below 84%."""
        sample = json.loads(SAMPLE.read_text())
        raw = np.load(LAB)
        w1t, b1, w2 = raw["w1t"], raw["b1"], raw["w2"]
        b2, w3, b3 = raw["b2"], raw["w3"], float(raw["b3"])
        cap = float(raw["cap"]) if "cap" in raw else 200.0
        two_views = bool(int(raw["perspective"])) if "perspective" in raw else False
        acc = np.zeros(w1t.shape[1] * (2 if two_views else 1), dtype=np.float64)
        agree = 0
        for row in sample:
            position = Position(str(row["fen"]))
            accumulator.refresh(position.state, w1t, b1, acc)
            white_score, _ = forward_from_accumulator(
                position.state, acc, w1t, w2, b2, w3, b3, cap
            )
            agree += (white_score > 0) == (int(row["cp"]) > 0)
        rate = agree / len(sample)
        self.assertGreaterEqual(rate, 0.84, f"sign agreement {rate * 100:.1f}% on lopsided")


if __name__ == "__main__":
    unittest.main()
