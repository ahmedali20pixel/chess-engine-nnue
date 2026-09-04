"""Which evaluation network the bitboard engine runs, and its weight tables.

  base  the 770-input net shipped since V5 (weights/eval_weights.npz); exact match to
        the python-chess engine, used by the equivalence tests
  ext   the 782-input net with the handcrafted inputs (weights/eval_ext_weights.npz),
        selected when its weights exist and AICHESS_NET is not "base"

Position keeps a first-layer accumulator built from W1T/B1 of the active network, so
the choice is made once, here, at import."""

from __future__ import annotations

import os

import numpy as np

from engine.nn_eval import _B1, _B2, _B3, _W1T, _W2, _W3
from engine_bb import nn_eval_ext

EXTENDED = os.environ.get("AICHESS_NET", "ext") != "base" and nn_eval_ext.available()

if EXTENDED:
    W1T, B1, W2, B2, W3, B3, CAP = nn_eval_ext.load_weights()
else:
    W1T, B1, W2, B2, W3, B3, CAP = _W1T, _B1, _W2, _B2, _W3, float(_B3), 200.0

NAME = "ext" if EXTENDED else "base"
INPUTS = int(W1T.shape[0])
_EXTRA = np.zeros(12, dtype=np.int64)


def describe() -> str:
    return f"{NAME} network, {INPUTS} inputs, cap {CAP:.0f}cp"
