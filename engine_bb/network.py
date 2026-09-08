"""Which evaluation network the bitboard engine runs, and its weight tables.

  base  the 770-input net shipped since V5 (weights/eval_weights.npz); exact match to
        the python-chess engine, used by the equivalence tests
  ext   the 782-input net with the handcrafted inputs (weights/eval_ext_weights.npz)

select() switches the module-level tables; Position and the eval functions read them
at call time, so the choice takes effect for every Position created afterwards. The
agent selects "ext" at import when its weights ship; tests select what they need."""

from __future__ import annotations

import numpy as np

from engine.nn_eval import _B1, _B2, _B3, _W1T, _W2, _W3
from engine_bb import nn_eval_ext

NAME = "base"
W1T: np.ndarray = _W1T
B1: np.ndarray = _B1
W2: np.ndarray = _W2
B2: np.ndarray = _B2
W3: np.ndarray = _W3
B3: float = float(_B3)
CAP: float = 200.0
EXTENDED = False
PERSPECTIVE = False  # two-view (mover-relative) net: the accumulator holds both views
KING_BUCKETS = 1  # >1: piece-square rows replicated per king bucket (bias as last row)
# Scale on the learned correction (material baseline untouched). 0.6 for the base net
# (PROGRESS.md, candidate D); the extended net is judged at 1.0 first.
CORRECTION_WEIGHT = 0.6


def select_file(path: str, correction_weight: float = 1.0) -> None:
    """Load a base-layout (770-input) network from an npz -- lab candidates."""
    global NAME, W1T, B1, W2, B2, W3, B3, CAP, EXTENDED, CORRECTION_WEIGHT, PERSPECTIVE
    global KING_BUCKETS
    raw = np.load(path)
    PERSPECTIVE = bool(int(raw["perspective"])) if "perspective" in raw else False
    KING_BUCKETS = int(raw["king_buckets"]) if "king_buckets" in raw else 1
    W1T = np.ascontiguousarray(raw["w1t"])
    B1 = np.ascontiguousarray(raw["b1"])
    W2 = np.ascontiguousarray(raw["w2"])
    B2 = np.ascontiguousarray(raw["b2"])
    W3 = np.ascontiguousarray(raw["w3"])
    B3 = float(raw["b3"])
    CAP = float(raw["cap"]) if "cap" in raw else 200.0
    EXTENDED = False
    CORRECTION_WEIGHT = correction_weight
    NAME = path


def select(name: str) -> None:
    global NAME, W1T, B1, W2, B2, W3, B3, CAP, EXTENDED, CORRECTION_WEIGHT, PERSPECTIVE
    global KING_BUCKETS
    PERSPECTIVE = False
    KING_BUCKETS = 1
    if name == "ext":
        if not nn_eval_ext.available():
            raise FileNotFoundError("extended network weights are not present")
        W1T, B1, W2, B2, W3, B3, CAP = nn_eval_ext.load_weights()
        EXTENDED = True
        CORRECTION_WEIGHT = 1.0
    elif name == "base":
        W1T, B1, W2, B2, W3, B3, CAP = _W1T, _B1, _W2, _B2, _W3, float(_B3), 200.0
        EXTENDED = False
        CORRECTION_WEIGHT = 0.6
    else:
        raise ValueError(name)
    NAME = name


def describe() -> str:
    return (
        f"{NAME} network, {int(W1T.shape[0])} inputs, cap {CAP:.0f}cp, "
        f"correction x{CORRECTION_WEIGHT}{', two views' if PERSPECTIVE else ''}"
        f"{f', {KING_BUCKETS} king buckets' if KING_BUCKETS > 1 else ''}"
    )
