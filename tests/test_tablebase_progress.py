"""The tablebase move must make progress, not just keep the win. In pawn endings Syzygy
DTZ ties across every winning move (it measures to the next zeroing move), and a tie
broken by generation order picked a king shuffle until threefold repetition drew a won
K+2P vs K in a real game (PROGRESS.md, "draw audit"). These pin the fix.
"""

import unittest

import chess

from engine.tablebase import probe_move

# From the audit game: Black to move, two connected-enough passers vs a bare king.
KPP_V_K = "5K2/8/7k/2p5/8/5p2/8/8 b - - 14 82"
KPP_V_K_2 = "5K2/7k/8/2p5/8/5p2/8/8 b - - 0 82"


class TablebaseMakesProgress(unittest.TestCase):
    def test_pawn_ending_prefers_a_pawn_move(self) -> None:
        for fen in (KPP_V_K, KPP_V_K_2):
            board = chess.Board(fen)
            move = probe_move(board)
            self.assertIsNotNone(move, "position should be covered by KPPvK")
            assert move is not None
            self.assertTrue(board.is_zeroing(move), f"{fen}: got {move.uci()}, not a pawn move")
            self.assertIn(move, board.legal_moves)

    def test_pawnless_ending_still_converts(self) -> None:
        """KQ vs K: no zeroing moves exist, so the DTZ tie-break carries the whole
        load, exactly as before the fix. Play it out from the probe alone and require a
        mate within the 50-move window."""
        board = chess.Board("8/8/8/3k4/8/8/4Q3/4K3 w - - 0 1")
        for _ in range(60):
            if board.is_game_over():
                break
            move = probe_move(board)
            assert move is not None
            board.push(move)
        self.assertTrue(board.is_checkmate(), f"did not convert: {board.fen()}")


class TablebaseUncoveredMaterial(unittest.TestCase):
    def test_kppvkr_is_not_probed(self) -> None:
        """Round 40 (live): KPPvKR, a 5-piece table we do not ship. The old policy
        skipped every move whose probe failed and chose among the rest, and the only
        probeable move was 66...Rg1?? (its capture reply reduces to KPPvK, shipped):
        it hung the rook and drew a mate-in-N. The position must fall back to search."""
        from pathlib import Path

        from engine.tablebase import probe_move

        board = chess.Board("8/8/4P3/8/4P3/2k5/5K2/1r6 b - - 0 66")
        self.assertIsNone(probe_move(board))
        syzygy = Path(__file__).resolve().parent.parent / "syzygy"
        self.assertNotIn("KPPvKR", [p.stem for p in syzygy.glob("*.rtbw")])


class TablebaseDoesNotSacrifice(unittest.TestCase):
    def test_two_rooks_keep_both_rooks(self) -> None:
        """KRRvK from the probe against the longest-resisting defence must mate without
        ever giving a rook away: DTZ counts to the next zeroing move, and an opponent's
        capture is one, so a bare min-DTZ rule sacrificed a rook here ("Re5 Kxe5")."""
        import chess.syzygy

        tablebase = chess.syzygy.open_tablebase(
            str(__import__("pathlib").Path(__file__).resolve().parent.parent / "syzygy")
        )
        board = chess.Board("8/8/8/8/3k4/8/3K4/R3R3 w - - 0 1")
        for _ in range(80):
            if board.is_game_over():
                break
            move = probe_move(board)
            assert move is not None
            board.push(move)
            self.assertEqual(len(board.pieces(chess.ROOK, chess.WHITE)), 2, board.fen())
            if board.is_game_over():
                break
            replies = list(board.legal_moves)
            longest = max(replies, key=lambda r: _dtz_after(tablebase, board, r))
            board.push(longest)
            self.assertEqual(len(board.pieces(chess.ROOK, chess.WHITE)), 2, board.fen())
        self.assertTrue(board.is_checkmate(), f"did not convert: {board.fen()}")


def _dtz_after(tablebase: "chess.syzygy.Tablebase", board: chess.Board, move: chess.Move) -> int:
    board.push(move)
    try:
        return int(tablebase.probe_dtz(board))
    finally:
        board.pop()


if __name__ == "__main__":
    unittest.main()
