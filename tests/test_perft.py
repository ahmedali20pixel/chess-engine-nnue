"""Perft tests: python-chess move generation checked against known-correct leaf counts.

Positions are the standard perft suite from the chess programming wiki: the start
position, "Kiwipete" (position 2, heavy on captures/promotions/castling), and position 3
(an endgame with en passant). Depth 5 on Kiwipete visits ~193M leaf nodes and is the slow
one; the rest finish in well under a second.
"""

import time
import unittest

import chess

from engine.movegen import perft

POSITIONS: dict[str, tuple[str, list[int]]] = {
    "start": (
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        [20, 400, 8902, 197281, 4865609],
    ),
    "kiwipete": (
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        [48, 2039, 97862, 4085603, 193690690],
    ),
    "position3": (
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        [14, 191, 2812, 43238, 674624],
    ),
}


class PerftTests(unittest.TestCase):
    def test_perft(self) -> None:
        for name, (fen, expected) in POSITIONS.items():
            for depth, want in enumerate(expected, start=1):
                with self.subTest(position=name, depth=depth):
                    board = chess.Board(fen)
                    start = time.perf_counter()
                    got = perft(board, depth)
                    elapsed = time.perf_counter() - start
                    print(f"{name:>10} depth={depth} nodes={got:>10} ({elapsed:6.2f}s)")
                    self.assertEqual(got, want)


if __name__ == "__main__":
    unittest.main()
