"""Static evaluation on the bitboard state: the trained network's forward pass
(engine/nn_eval.py) fed the twelve piece bitboards directly -- the state array already
holds them in the order the network expects, so no conversion happens at all.

Same numbers as engine/eval.py: material + CORRECTION_WEIGHT * (net - material)."""

from __future__ import annotations

import numpy as np

from engine.nn_eval import _B1, _B2, _B3, _W1T, _W2, _W3, _forward
from engine_bb.accumulator import forward_from_accumulator

CORRECTION_WEIGHT = 0.6  # 1.0 == the network exactly as trained


def evaluate_state(state: np.ndarray) -> int:
    """Mover-perspective centipawns for the side to move in `state` (from scratch)."""
    white_to_move = int(state[12]) == 0
    output, material = _forward(state[:12], white_to_move, _W1T, _B1, _W2, _B2, _W3, _B3)
    white_score = material + CORRECTION_WEIGHT * (output - material)
    return int(white_score if white_to_move else -white_score)


def evaluate_position(state: np.ndarray, acc: np.ndarray) -> int:
    """The same number from the position's first-layer accumulator."""
    white_to_move = int(state[12]) == 0
    output, material = forward_from_accumulator(state, acc, _W1T, _W2, _B2, _W3, _B3)
    white_score = material + CORRECTION_WEIGHT * (output - material)
    return int(white_score if white_to_move else -white_score)
