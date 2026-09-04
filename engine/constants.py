"""Shared constants: piece values and search bounds."""

import numpy as np

# Indexed by chess.PieceType (1=pawn .. 6=king); index 0 is the "no piece" sentinel.
# The king carries no material value -- it is never traded, so it never enters the sum.
PIECE_VALUE = np.array([0, 100, 320, 330, 500, 900, 0], dtype=np.int32)

MATE = 1_000_000
INF = 10_000_000
MAX_PLY = 64
