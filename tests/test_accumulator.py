"""The incremental first-layer accumulator must match a from-scratch rebuild after any
sequence of pushes and pops -- captures, en passant, castling, promotions, null moves
-- to within float32 rounding (the accumulator is stored in the weights' precision
and pop reverses push's row updates), and the resulting evaluation must sit within
1 cp of the python-chess engine's evaluate_board. Anything beyond rounding fails."""

import random
import unittest

import chess
import numpy as np

from bitboard import core
from bitboard.position import Position
from engine.eval import evaluate_board
from engine.nn_eval import _B1, _W1T
from engine_bb import accumulator
from engine_bb.eval import evaluate_position, evaluate_state


class AccumulatorMatchesScratch(unittest.TestCase):
    def test_random_games_with_pops_and_null_moves(self) -> None:
        rng = random.Random(17)
        board = chess.Board()
        position = Position()
        scratch = np.zeros_like(position.acc, dtype=np.float64)
        # float32 rows summed in a different order: a few units in the last place.
        drift_limit = 1e-3
        checked = 0
        for _ in range(6000):
            if board.is_game_over():
                board = chess.Board()
                position = Position()
            moves = list(board.legal_moves)
            spicy = [
                m for m in moves
                if m.promotion or board.is_en_passant(m) or board.is_castling(m)
            ]
            move = rng.choice(spicy) if spicy and rng.random() < 0.7 else rng.choice(moves)
            m = position.parse_uci(move.uci())
            # Try a sibling first and pop it, so the restore path is exercised too.
            sibling = position.parse_uci(rng.choice(moves).uci())
            position.push(sibling)
            position.pop()
            position.push(m)
            board.push(move)
            if not board.is_check() and rng.random() < 0.3:
                core.make_null(position.state, position.undo)
                core.unmake_null(position.state, position.undo)
            accumulator.refresh(position.state, _W1T, _B1, scratch)
            drift = float(np.max(np.abs(scratch - position.acc)))
            self.assertLess(drift, drift_limit, f"accumulator drifted {drift} at {board.fen()}")
            # The evaluation through the accumulator may sit 1cp from the float64
            # reference (int() boundary), the tolerance the equivalence test uses.
            through_acc = evaluate_position(position.state, position.acc)
            self.assertLessEqual(abs(through_acc - evaluate_state(position.state)), 1, board.fen())
            self.assertLessEqual(
                abs(evaluate_position(position.state, position.acc) - evaluate_board(board)),
                1,
                board.fen(),
            )
            checked += 1
        self.assertGreater(checked, 5000)


if __name__ == "__main__":
    unittest.main()
