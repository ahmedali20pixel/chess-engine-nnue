"""Forward pass of the extended eval network (782 inputs) from the bitboard state: the
first layer's piece-square part comes from the accumulator kept on the Position, the
side-to-move, material and twelve handcrafted inputs are applied at evaluation time,
then the dense layers and the tanh cap. Weights from weights/eval_ext_weights.npz
(training/train_ext.py). Loaded lazily so the module imports even before a model has
been trained; `available()` says whether it can be used."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numba import njit

from bitboard import core
from engine.features import FEATURE_COUNT, MATERIAL_INDEX, MATERIAL_SCALE, SIDE_TO_MOVE_INDEX
from engine.features_ext import EXTRA_COUNT, FEATURE_SCALE
from engine_bb.accumulator import core_value
from engine_bb.features_nb import extra_features

# Experimental networks live under data/eval_lab (not packaged) until one is accepted;
# an accepted one is copied to weights/eval_ext_weights.npz, which is what ships.
_WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "weights" / "eval_ext_weights.npz"


def available() -> bool:
    return _WEIGHTS_PATH.exists()


Weights = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]


def load_weights() -> Weights:
    raw = np.load(_WEIGHTS_PATH)
    return (
        np.ascontiguousarray(raw["w1t"]),
        np.ascontiguousarray(raw["b1"]),
        np.ascontiguousarray(raw["w2"]),
        np.ascontiguousarray(raw["b2"]),
        np.ascontiguousarray(raw["w3"]),
        float(raw["b3"]),
        float(raw["cap"]),
    )


@njit(cache=False)
def forward_ext(
    state: np.ndarray,
    acc: np.ndarray,
    extra: np.ndarray,
    w1t: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    w3: np.ndarray,
    b3: float,
    cap: float,
) -> tuple[float, float]:
    """(white-perspective output, raw material). `extra` is a 12-int scratch array."""
    material = 0
    for plane in range(12):
        sign = 1 if plane < 6 else -1
        material += sign * core_value(plane) * core.popcount(state[plane])
    extra_features(state, extra)
    size = acc.shape[0]
    hidden = np.empty(size, dtype=np.float64)
    white_to_move = int(state[12]) == 0
    material_feature = material / MATERIAL_SCALE
    for j in range(size):
        h = acc[j] + w1t[MATERIAL_INDEX, j] * material_feature
        if white_to_move:
            h += w1t[SIDE_TO_MOVE_INDEX, j]
        for k in range(EXTRA_COUNT):
            h += w1t[FEATURE_COUNT + k, j] * (extra[k] / FEATURE_SCALE)
        hidden[j] = h if h > 0.0 else 0.0
    out = b3
    for i in range(32):
        s = b2[i]
        for j in range(size):
            s += w2[i, j] * hidden[j]
        if s > 0.0:
            out += w3[i] * s
    return material * 1.0 + cap * np.tanh(out), material * 1.0
