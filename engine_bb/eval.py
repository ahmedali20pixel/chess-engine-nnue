"""Static evaluation on the bitboard state with whichever network engine_bb.network
has selected: the base 770-input net (bit-identical to engine/eval.py, used by the
equivalence tests) or the extended 782-input net. Both share the first-layer
accumulator kept on the Position; the extended net adds the twelve handcrafted inputs
at evaluation time."""

from __future__ import annotations

import numpy as np

from engine.nn_eval import _B1, _B2, _B3, _W1T, _W2, _W3, _forward
from engine_bb import network
from engine_bb.accumulator import forward_from_accumulator
from engine_bb.nn_eval_ext import forward_ext

_EXTRA = np.zeros(12, dtype=np.int64)


def evaluate_state(state: np.ndarray) -> int:
    """Mover-perspective centipawns, from scratch, base network (the reference)."""
    white_to_move = int(state[12]) == 0
    output, material = _forward(state[:12], white_to_move, _W1T, _B1, _W2, _B2, _W3, _B3)
    white_score = material + 0.6 * (output - material)
    return int(white_score if white_to_move else -white_score)


def evaluate_position(state: np.ndarray, acc: np.ndarray) -> int:
    """Mover-perspective centipawns from the position's accumulator, active network."""
    white_to_move = int(state[12]) == 0
    if network.EXTENDED:
        output, material = forward_ext(
            state, acc, _EXTRA, network.W1T, network.W2, network.B2, network.W3,
            network.B3, network.CAP,
        )
    else:
        output, material = forward_from_accumulator(
            state, acc, network.W1T, network.W2, network.B2, network.W3, network.B3, network.CAP
        )
    white_score = material + network.CORRECTION_WEIGHT * (output - material)
    return int(white_score if white_to_move else -white_score)
