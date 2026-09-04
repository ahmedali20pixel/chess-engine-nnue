"""Regression test for the TT mate-score ply-rebasing bug identified during the
Task 1 qsearch investigation (see PROGRESS.md): a mate score is only meaningful
relative to the ply it was computed at, but a TT entry can be read back at a different
ply (a later iterative-deepening pass, or a genuine transposition). Storing/retrieving
the raw score without rebasing corrupts mate-distance reporting across that boundary.
"""

import unittest

from engine.constants import MATE, MAX_PLY
from engine.search import _tt_retrieve_score, _tt_store_score


class TTMateScoreRebasing(unittest.TestCase):
    def test_round_trip_is_identity_when_read_at_the_same_ply(self) -> None:
        for ply in (0, 1, 5, 20):
            for score in (-MATE + 3, MATE - 7, 150, -150, 0):
                stored = _tt_store_score(score, ply)
                self.assertEqual(_tt_retrieve_score(stored, ply), score)

    def test_mate_score_stored_at_one_ply_reconstructs_correctly_at_another(self) -> None:
        # A checkmate found 3 plies into a search where this node sits at ply=4.
        ply_when_found = 4
        raw_score = -MATE + ply_when_found
        stored = _tt_store_score(raw_score, ply_when_found)

        # The exact same position is reached via a transposition at ply=7 in a
        # different (or later) search. The bug: returning `stored` (or `raw_score`)
        # unadjusted would misreport the mate as being 3 plies closer or further than
        # it actually is from this new vantage point.
        ply_on_reuse = 7
        reconstructed = _tt_retrieve_score(stored, ply_on_reuse)
        expected = -MATE + ply_on_reuse
        self.assertEqual(reconstructed, expected)

    def test_ordinary_scores_are_never_adjusted(self) -> None:
        for ply in (0, 1, 10, 50):
            for score in (-500, -1, 0, 1, 500, MATE - MAX_PLY - 1, -(MATE - MAX_PLY) + 1):
                self.assertEqual(_tt_store_score(score, ply), score)
                self.assertEqual(_tt_retrieve_score(score, ply), score)


if __name__ == "__main__":
    unittest.main()
