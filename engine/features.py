"""Board -> feature vector for the eval network. Shared by training/ (torch) and the
runtime (onnxruntime) so the two can never encode a position differently.

770 features: 12 piece-type/colour planes over the 64 squares (white pawn..king, then
black pawn..king), a side-to-move flag, and the raw material balance. Absolute, not
turn-relative: the network predicts a White-perspective score, and callers flip the sign
when Black is to move.

The material feature is redundant with the piece planes -- a network with enough training
can recover material count from them alone -- but summing 64 one-hot positions per piece
type into a running total is exactly the kind of thing gradient descent is slow to find
unassisted, and material is by far the strongest signal in a position. Handing it over
directly, alongside the planes a bigger positional signal can still be learned from, is a
standard trick (comparable to NNUE's own feature choices) and made a measurable difference
here: without it the net underweighted material so badly that search happily hung pieces.

Encoding runs at every leaf and quiescence node, so the inner loop is numba-compiled
over python-chess's bitboards rather than iterating piece_map(). Output is bit-identical
to the plain-Python reference kept in tests/test_features.py, which is what training/
effectively trained against. Compiled at import (see the warm-up at the bottom) so the
one-off compile lands in the init budget, not on the clock; no on-disk cache, since the
platform filesystem is read-only outside /tmp.
"""

import chess
import numpy as np
from numba import njit

FEATURE_COUNT = 770

_PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
_PIECE_VALUE = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}
_VALUE_BY_TYPE = np.array([0, 100, 320, 330, 500, 900, 0], dtype=np.int64)

SIDE_TO_MOVE_INDEX = 768
MATERIAL_INDEX = 769
MATERIAL_SCALE = 1000.0  # keeps this feature on roughly the same scale as the 0/1 planes


@njit(cache=False)
def _fill(masks: np.ndarray, white_to_move: bool, out: np.ndarray) -> None:
    material = 0
    for plane in range(12):
        mask = masks[plane]
        value = _VALUE_BY_TYPE[plane % 6 + 1]
        sign = 1 if plane < 6 else -1
        square = 0
        while mask:
            if mask & np.uint64(1):
                out[plane * 64 + square] = 1.0
                material += sign * value
            mask >>= np.uint64(1)
            square += 1
    out[SIDE_TO_MOVE_INDEX] = 1.0 if white_to_move else 0.0
    out[MATERIAL_INDEX] = material / MATERIAL_SCALE


def encode_features(board: chess.Board) -> np.ndarray:
    masks = np.empty(12, dtype=np.uint64)
    index = 0
    for color in (chess.WHITE, chess.BLACK):
        for piece_type in _PIECE_TYPES:
            masks[index] = board.pieces_mask(piece_type, color)
            index += 1
    features = np.zeros(FEATURE_COUNT, dtype=np.float32)
    _fill(masks, board.turn == chess.WHITE, features)
    return features


# Compile now, at import, inside the init budget.
encode_features(chess.Board())
