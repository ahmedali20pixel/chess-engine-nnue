"""The eval network's forward pass, run directly in numba instead of through onnxruntime.

The network (training/train.py) is 770 -> 256 -> 32 -> 1 with a tanh-capped correction
on top of the material baseline. Its input is almost entirely zeros: at most 32 of the
768 piece-square features are set, plus the side-to-move flag and the material term.
So the first layer is not a matrix product at all -- it is the bias plus the sum of at
most 34 weight columns, the way NNUE-style evaluators do it. onnxruntime cannot know
that, and a Gemm over a dense 770-vector plus the Python/ORT call overhead was ~8us per
node on top of ~3us to build the vector. This does the same arithmetic in a compiled
loop straight from the piece bitboards, with no feature vector built at all.

Weights ship as weights/eval_weights.npz, exported from weights/eval.onnx by
training/export_weights.py; tests/test_nn_eval.py pins this forward pass to the ONNX
session's output over thousands of positions.
"""

from pathlib import Path

import chess
import numpy as np
from numba import njit

from engine.features import MATERIAL_SCALE

_WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "weights" / "eval_weights.npz"
CORRECTION_CAP_CP = 200.0

_raw = np.load(_WEIGHTS_PATH)
_W1T = np.ascontiguousarray(_raw["w1t"])  # (770, 256)
_B1 = np.ascontiguousarray(_raw["b1"])  # (256,)
_W2 = np.ascontiguousarray(_raw["w2"])  # (32, 256)
_B2 = np.ascontiguousarray(_raw["b2"])  # (32,)
_W3 = np.ascontiguousarray(_raw["w3"])  # (32,)
_B3 = float(_raw["b3"])
_VALUE_BY_TYPE = np.array([0, 100, 320, 330, 500, 900, 0], dtype=np.int64)
_PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)


@njit(cache=False)
def _forward(
    masks: np.ndarray,
    white_to_move: bool,
    w1t: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    w3: np.ndarray,
    b3: float,
) -> tuple[float, float]:
    # float64 accumulation: exact for sums of a few dozen float32 values, and therefore
    # bit-identical to the incremental accumulator in engine_bb/accumulator.py.
    hidden = b1.astype(np.float64)
    material = 0
    for plane in range(12):
        mask = masks[plane]
        value = _VALUE_BY_TYPE[plane % 6 + 1]
        sign = 1 if plane < 6 else -1
        square = 0
        while mask:
            if mask & np.uint64(1):
                row = w1t[plane * 64 + square]
                for j in range(256):
                    hidden[j] += row[j]
                material += sign * value
            mask >>= np.uint64(1)
            square += 1
    if white_to_move:
        row = w1t[768]
        for j in range(256):
            hidden[j] += row[j]
    material_feature = material / MATERIAL_SCALE
    row = w1t[769]
    for j in range(256):
        hidden[j] += row[j] * material_feature
    for j in range(256):
        if hidden[j] < 0.0:
            hidden[j] = 0.0
    out = b3
    for i in range(32):
        acc = b2[i]
        for j in range(256):
            acc += w2[i, j] * hidden[j]
        if acc > 0.0:
            out += w3[i] * acc
    return material * 1.0 + CORRECTION_CAP_CP * np.tanh(out), material * 1.0


def network_white_score(board: chess.Board) -> tuple[float, float]:
    """(white-perspective network output in centipawns, raw material in centipawns) --
    the same two numbers eval.py used to get from onnxruntime and the feature vector."""
    masks = np.empty(12, dtype=np.uint64)
    index = 0
    for color in (chess.WHITE, chess.BLACK):
        for piece_type in _PIECE_TYPES:
            masks[index] = board.pieces_mask(piece_type, color)
            index += 1
    score, material = _forward(masks, board.turn == chess.WHITE, _W1T, _B1, _W2, _B2, _W3, _B3)
    return float(score), float(material)


# Compile now, at import, inside the init budget.
network_white_score(chess.Board())
