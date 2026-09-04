"""Regression tests for the per-move time budget (engine/clock.py) and its effect on
search depth. See PROGRESS.md, "search time-budget widening", for the investigation:
iterative deepening was confirmed to always respect its computed deadline exactly (a
direct-deadline test reached depth 6 in a real 10s window with no premature exit) --
the actual lever was that the budget *formula* allocated a needlessly small fraction of
the real contract clock (120s + 0.5s/move) to any single move.
"""

import unittest

import chess

from engine.clock import budget_seconds
from tests.engine_under_test import Searcher

# Round 5 vs milan (loss): after 46.Rxf6 (winning a piece Black cannot legally
# recapture -- Kxf6 would move into check from Qf2 down the open f-file), the old,
# narrower time budget only reached nominal depth 3 at realistic time_left_ms values,
# missing that the passive king retreats (Kh8/Kf8) walk straight into a forced mate
# (Rxf7+, Qf6+, Qg7#) while the active c3c2 does not.
FEN_ROUND5_AFTER_RXF6 = "2r5/P4pk1/5R1p/8/4p3/1Pp1P3/5QPP/6K1 b - - 0 46"
_PASSIVE_KING_RETREATS = {"g7h8", "g7f8", "g7g8", "g7h7"}


class TimeBudgetScalesWithClock(unittest.TestCase):
    """The budget formula must give meaningfully more thinking time as time_left_ms
    grows, for the same position -- otherwise widening the constants in clock.py
    wouldn't actually translate into deeper search."""

    def test_budget_grows_with_time_left(self) -> None:
        board = chess.Board()
        legal_count = len(list(board.legal_moves))
        budgets = [
            budget_seconds(t, board, legal_count)
            for t in (1_000, 5_000, 25_000, 60_000, 120_000)
        ]
        self.assertEqual(budgets, sorted(budgets))
        self.assertLess(budgets[0], budgets[-1] / 3)

    def test_never_exceeds_half_the_clock(self) -> None:
        """The hard safety clamp must hold regardless of the moves-left constants."""
        board = chess.Board()
        legal_count = len(list(board.legal_moves))
        for t in (500, 1_000, 5_000, 30_000, 120_000, 600_000):
            self.assertLessEqual(budget_seconds(t, board, legal_count), t / 1000 / 2 + 1e-9)


class Round5PassiveKingRegression(unittest.TestCase):
    """Locks in the fix: at realistic post-blunder time budgets, the engine must find
    the active defense (pushing the passed c-pawn) rather than a passive king retreat
    that walks into the forced mate actually played in the real game."""

    def test_real_clock_avoids_passive_retreat(self) -> None:
        """At Black's actual clock reading in the live game (51.7s) the widened budget
        reaches depth 5 and plays c3c2 every run. Lower clocks (10-25s) land on the
        depth-3/4 boundary where tied scores are broken at random, so they are not
        asserted here -- a flaky guard is worse than none."""
        searcher = Searcher()
        move = searcher.choose_move(FEN_ROUND5_AFTER_RXF6, time_left_ms=51_725)
        self.assertNotIn(move, _PASSIVE_KING_RETREATS)


if __name__ == "__main__":
    unittest.main()
