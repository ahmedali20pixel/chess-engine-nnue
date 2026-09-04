"""Static evaluation: a small network trained on Lichess's Stockfish-annotated position
database (see training/), run as a numba forward pass straight from the piece bitboards
(engine/nn_eval.py) -- the same arithmetic the exported ONNX graph describes, without
building a 770-vector or paying an onnxruntime call per node.

The network's output is `material + 200 * tanh(correction)` (training/train.py). Probing
the shipped model over random positions shows the correction cancels a whole pawn in
~17% of positions and a whole knight in ~12% -- and the Round-6 first error was exactly
that: a clean extra pawn priced at +25 against +77 for a quiet move. CORRECTION_WEIGHT
scales only the learned correction, never the material baseline, so the net's positional
judgement is kept but can no longer talk the search out of free material.
"""

import chess

from engine.nn_eval import network_white_score

CORRECTION_WEIGHT = 0.6  # 1.0 == the network exactly as trained


def evaluate_board(board: chess.Board) -> int:
    """A White-perspective net, flipped to the mover's perspective for the search."""
    output, material = network_white_score(board)
    white_score = material + CORRECTION_WEIGHT * (output - material)
    mover_score = white_score if board.turn == chess.WHITE else -white_score
    return int(mover_score)


# Warm now, at import, inside the init budget rather than on the clock.
evaluate_board(chess.Board())
