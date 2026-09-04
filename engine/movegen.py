"""Move generation. python-chess is the ground truth; perft tests hold it to that."""

import chess


def perft(board: chess.Board, depth: int) -> int:
    """Count leaf nodes reachable in exactly `depth` plies from `board`.

    Bulk-counts the last ply (returns len(legal_moves) instead of pushing each one),
    since the resulting positions are never inspected. This is the standard perft
    optimisation and cuts the push/pop count by roughly the branching factor.
    """
    if depth == 0:
        return 1
    moves = list(board.legal_moves)
    if depth == 1:
        return len(moves)
    nodes = 0
    for move in moves:
        board.push(move)
        nodes += perft(board, depth - 1)
        board.pop()
    return nodes
