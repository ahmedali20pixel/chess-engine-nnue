"""Differential gate: the bitboard core must agree with python-chess at every position
it will ever be asked about. Random games are stepped move by move and, at every
position, the full legal move set, check status, per-move capture / en-passant /
zeroing / gives-check flags, the FEN, the state after make+unmake, and the
transposition-key equivalence classes are compared. A biased generator keeps the
games in the territory where generators break: promotions (including under-
promotions), en passant, castling with every rights combination, checks.

Game count comes from BITBOARD_DIFF_GAMES (default 300 for the quick run; the
verification gate runs 5000). Any single mismatch fails.
"""

import os
import random
import unittest
from collections.abc import Hashable

import chess

from bitboard import core
from bitboard.position import Position, move_uci

PATHOLOGICAL = [
    # en passant that would expose the king along the rank (illegal)
    "8/8/8/2k5/2pP4/8/B7/4K3 b - d3 0 1",
    "8/8/8/8/k2Pp2Q/8/8/2K5 b - d3 0 1",
    # en passant capture that is a discovered check on the opponent
    "8/8/8/3k4/2pP4/8/8/3K3R b - d3 0 1",
    # promotion with check, underpromotion to knight with check
    "1r6/P1k5/8/8/8/8/8/4K3 w - - 0 1",
    "3k4/1P6/8/8/8/8/8/4K3 w - - 0 1",
    # castling through / out of / into attack
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "r3k2r/8/8/8/8/8/8/R2QK2R b KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1",
    "4k3/8/8/8/8/1b6/8/R3K2R w KQ - 0 1",
    "r3k3/8/8/8/8/8/8/4K2R w Kq - 0 1",
    # pins of every kind
    "4k3/4r3/8/8/8/8/4N3/4K3 w - - 0 1",
    "4k3/8/8/1b6/8/3N4/8/5K2 w - - 0 1",
    "4k3/8/8/8/8/8/3r4/3K4 w - - 0 1",
    "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    # double check, checks by pawn
    "4k3/8/8/8/8/8/3p4/4K3 w - - 0 1",
    "r3k2r/8/8/8/8/8/3p4/R3K2R w KQkq - 0 1",
    # stalemate-ish and bare kings
    "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
    "8/8/8/8/8/8/8/K6k w - - 0 1",
]


def _pychess_key(board: chess.Board) -> Hashable:
    return board._transposition_key()


class Differential(unittest.TestCase):
    def check_position(
        self, board: chess.Board, position: Position, keys: dict[Hashable, int]
    ) -> None:
        fen = board.fen()
        self.assertEqual(position.fen(), fen, "fen mismatch")
        ours = sorted(move_uci(m) for m in position.legal_moves())
        theirs = sorted(m.uci() for m in board.legal_moves)
        self.assertEqual(ours, theirs, f"legal moves differ in {fen}")
        self.assertEqual(position.is_check(), board.is_check(), f"is_check in {fen}")
        caps_ours = sorted(move_uci(m) for m in position.legal_captures())
        caps_theirs = sorted(m.uci() for m in board.generate_legal_captures())
        self.assertEqual(caps_ours, caps_theirs, f"captures differ in {fen}")
        before = position.state.copy()
        for m in position.legal_moves():
            pm = chess.Move.from_uci(move_uci(m))
            self.assertEqual(
                position.is_capture(m), board.is_capture(pm), f"is_capture {pm} {fen}"
            )
            self.assertEqual(
                position.is_en_passant(m), board.is_en_passant(pm), f"is_en_passant {pm} {fen}"
            )
            self.assertEqual(position.is_zeroing(m), board.is_zeroing(pm), f"is_zeroing {pm} {fen}")
            self.assertEqual(
                position.gives_check(m), board.gives_check(pm), f"gives_check {pm} {fen}"
            )
            position.push(m)
            board.push(pm)
            self.assertEqual(position.fen(), board.fen(), f"fen after {pm} from {fen}")
            self.assertEqual(
                int(core.compute_key(position.state)), int(position.state[17]),
                f"incremental key drifted after {pm} from {fen}",
            )
            position.pop()
            board.pop()
            self.assertTrue(
                (position.state == before).all(), f"unmake round trip after {pm} in {fen}"
            )
        # Transposition-key equivalence: python-chess keys and ours must partition
        # positions identically.
        theirs_key = _pychess_key(board)
        ours_key = position.transposition_key()
        if theirs_key in keys:
            self.assertEqual(keys[theirs_key], ours_key, f"key equivalence broke in {fen}")
        keys[theirs_key] = ours_key
        self.assertEqual(len(set(keys.values())), len(keys), f"two positions share our key: {fen}")

    def play_random_game(
        self, rng: random.Random, start_fen: str | None, keys: dict[Hashable, int]
    ) -> int:
        board = chess.Board(start_fen) if start_fen else chess.Board()
        position = Position(board.fen())
        plies = 0
        while not board.is_game_over(claim_draw=False) and plies < 200:
            self.check_position(board, position, keys)
            moves = list(board.legal_moves)
            # Bias toward the interesting stuff when it exists.
            spicy = [
                m for m in moves
                if m.promotion
                or board.is_en_passant(m)
                or board.is_castling(m)
                or board.gives_check(m)
            ]
            move = rng.choice(spicy) if spicy and rng.random() < 0.6 else rng.choice(moves)
            board.push(move)
            position.push(position.parse_uci(move.uci()))
            plies += 1
        self.check_position(board, position, keys)
        return plies

    def test_pathological_positions(self) -> None:
        keys: dict[Hashable, int] = {}
        for fen in PATHOLOGICAL:
            board = chess.Board(fen)
            self.check_position(board, Position(fen), keys)

    def test_random_games(self) -> None:
        games = int(os.environ.get("BITBOARD_DIFF_GAMES", "300"))
        rng = random.Random(2026)
        total = 0
        keys: dict[Hashable, int] = {}
        starts = [None, *PATHOLOGICAL]
        for g in range(games):
            start = starts[g % len(starts)] if g % 3 == 0 else None
            total += self.play_random_game(rng, start, keys)
        print(f"differential: {games} games, {total} plies checked", flush=True)


if __name__ == "__main__":
    unittest.main()
