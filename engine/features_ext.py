"""Handcrafted inputs appended to the 770 piece-square features for the extended eval
network: the concepts a small MLP on raw squares cannot derive but our live losses
keep turning on (PROGRESS.md: own-king pawn pushes in four games, passive shuffling,
material undervalued in simplified positions). Twelve integers, six per side, computed
here in plain Python for training (and as the reference for the runtime numba version
in engine_bb/features_nb.py, which tests/test_features_ext.py pins to this one):

  shelter      own pawns on the king's file and the two adjacent files, on the two
               ranks in front of the king (0-6)
  open_files   files among those three with no own pawn at all (0-3)
  passed       own passed pawns (0-8)
  passed_rank  rank of the most advanced own passed pawn, from the mover's side (0-7)
  mobility     pseudo-legal moves for the side (as if it were to move), capped at 63
  can_castle   1 if either castling right remains

Order: white's six then black's six. Values are small integers; the network sees them
divided by FEATURE_SCALE."""

from __future__ import annotations

import chess
import numpy as np

from engine.features import FEATURE_COUNT, encode_features

EXTRA_COUNT = 12
EXTENDED_COUNT = FEATURE_COUNT + EXTRA_COUNT
FEATURE_SCALE = 8.0


def _shelter_and_files(board: chess.Board, color: chess.Color) -> tuple[int, int]:
    king = board.king(color)
    assert king is not None
    kf, kr = chess.square_file(king), chess.square_rank(king)
    own_pawns = board.pieces(chess.PAWN, color)
    forward = 1 if color == chess.WHITE else -1
    shelter = 0
    open_files = 0
    for f in (kf - 1, kf, kf + 1):
        if not 0 <= f < 8:
            continue
        file_pawns = [sq for sq in own_pawns if chess.square_file(sq) == f]
        if not file_pawns:
            open_files += 1
        for r in (kr + forward, kr + 2 * forward):
            if 0 <= r < 8 and chess.square(f, r) in own_pawns:
                shelter += 1
    return shelter, open_files


def _passed(board: chess.Board, color: chess.Color) -> tuple[int, int]:
    own = board.pieces(chess.PAWN, color)
    enemy = board.pieces(chess.PAWN, not color)
    count = 0
    best = 0
    for sq in own:
        f, r = chess.square_file(sq), chess.square_rank(sq)
        blocked = False
        for esq in enemy:
            ef, er = chess.square_file(esq), chess.square_rank(esq)
            ahead = er > r if color == chess.WHITE else er < r
            if abs(ef - f) <= 1 and ahead:
                blocked = True
                break
        if not blocked:
            count += 1
            relative = r if color == chess.WHITE else 7 - r
            best = max(best, relative)
    return count, best


def _mobility(board: chess.Board, color: chess.Color) -> int:
    if board.turn == color:
        return min(63, sum(1 for _ in board.pseudo_legal_moves))
    board.turn = color
    try:
        return min(63, sum(1 for _ in board.pseudo_legal_moves))
    finally:
        board.turn = not color


def extra_features(board: chess.Board) -> list[int]:
    out: list[int] = []
    for color in (chess.WHITE, chess.BLACK):
        shelter, open_files = _shelter_and_files(board, color)
        passed, passed_rank = _passed(board, color)
        mobility = _mobility(board, color)
        can_castle = int(
            board.has_kingside_castling_rights(color) or board.has_queenside_castling_rights(color)
        )
        out.extend([shelter, open_files, passed, passed_rank, mobility, can_castle])
    return out


def encode_features_extended(board: chess.Board) -> np.ndarray:
    features = np.empty(EXTENDED_COUNT, dtype=np.float32)
    features[:FEATURE_COUNT] = encode_features(board)
    features[FEATURE_COUNT:] = np.asarray(extra_features(board), dtype=np.float32) / FEATURE_SCALE
    return features
