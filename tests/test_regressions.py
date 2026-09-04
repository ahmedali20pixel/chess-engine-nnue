"""Regression tests from real rated-game losses. Each position here comes from an actual
game, with the exact mechanism understood and documented before the test was written --
see PROGRESS.md for the full investigation behind each one.
"""

import unittest

import chess

from tests.engine_under_test import Searcher, open_on_python_chess


class Round2Bxa7Regression(unittest.TestCase):
    """Round 2 vs atheon-time's-conflux (loss). White played 17.Bxa7??, missing that
    17...Rxc2+ 18.Qxc2 Bxc2 19.Kxc2 wins White's queen for a rook and bishop.

    Investigated in depth (see PROGRESS.md, "qsearch correctness and Round-2
    regression"): this is NOT a qsearch design bug. Every move in the winning
    combination (Rxc2+, Qxc2, Bxc2) is a capture, and captures-only quiescence already
    covers the entire sequence -- confirmed by testing with qsearch entirely disabled,
    which does not remove the need for depth to find the refutation. The actual
    mechanism: searching Black's reply to Bxa7 at fixed depths shows Rxc2+ is invisible
    at depths 1-4 and only found at depth 5. v3's real-game budget only reaches nominal
    depth 3 here, one White move short of what's needed to see it.

    These two tests lock in what's already true (protect it from regressing when
    search code changes) and track what's still broken (so progress becomes visible
    without re-deriving this investigation from scratch).
    """

    FEN_AFTER_BXA7 = "2rq1rk1/Bp2ppbp/3p2p1/8/4b1P1/1N5P/PPP1QP1R/2KR4 b - - 0 17"
    FEN_BEFORE_BXA7 = "2rq1rk1/pp2ppbp/3p2p1/8/4b1P1/1N2B2P/PPP1QP1R/2KR4 w - - 2 17"

    def test_sufficient_depth_finds_the_refutation(self) -> None:
        """Given real search depth, Black's engine must recognize Rxc2+ as winning.
        This already holds today; a future search change (e.g. LMR) breaking it would
        silently reopen this exact tactical blindness."""
        board = chess.Board(self.FEN_AFTER_BXA7)
        searcher = Searcher()
        move = searcher.choose_move(self.FEN_AFTER_BXA7, time_left_ms=1_000_000)
        # Either capture order wins the queen: Stockfish (d22) scores 17...Rxc2+ at
        # +601 and 17...Bxc2 (18.Qxc2 Rxc2+ transposes) at +640 for Black.
        self.assertIn(move, {"c8c2", "e4c2"}, "Black should win the queen on c2")
        self.assertIn(chess.Move.from_uci(move), board.legal_moves)

    @open_on_python_chess
    def test_realistic_budget_avoids_the_blunder(self) -> None:
        """KNOWN GAP, not yet fixed: at the actual time White had in the real game
        (~94s), the search does not reach the depth needed to see the refutation and
        still plays Bxa7. Expected to start passing once search speed/depth work
        (profiling-driven, see PROGRESS.md) lets nominal depth 5+ be reached at
        realistic budgets in a middlegame position of this complexity. Flip this from
        expectedFailure to a plain assertion once it passes for real -- don't leave it
        silently expected-to-fail after the underlying issue is actually fixed.
        """
        searcher = Searcher()
        move = searcher.choose_move(self.FEN_BEFORE_BXA7, time_left_ms=94_337)
        self.assertNotEqual(move, "e3a7", "White should not walk into Rxc2+ Qxc2 Bxc2")


if __name__ == "__main__":
    unittest.main()
