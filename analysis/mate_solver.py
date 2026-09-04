"""Independent forced-mate verifier (NOT our engine) -- exhaustive minimax with a node
budget, used only to confirm candidate FENs are genuinely mate-in-N before testing our
engine against them.
"""

import chess


class Aborted(Exception):
    pass


def mate_in(board: chess.Board, n: int, budget: list[int]) -> chess.Move | None:
    if n <= 0:
        return None
    for move in board.legal_moves:
        budget[0] -= 1
        if budget[0] <= 0:
            raise Aborted
        board.push(move)
        if board.is_checkmate():
            board.pop()
            return move
        if n == 1 or board.is_game_over():
            board.pop()
            continue
        forced = True
        for reply in board.legal_moves:
            budget[0] -= 1
            if budget[0] <= 0:
                board.pop()
                raise Aborted
            board.push(reply)
            sub = mate_in(board, n - 1, budget)
            board.pop()
            if sub is None:
                forced = False
                break
        board.pop()
        if forced:
            return move
    return None


def classify(fen: str, max_n: int = 4, node_budget: int = 2_000_000) -> tuple[int, str] | str:
    board = chess.Board(fen)
    for n in range(1, max_n + 1):
        budget = [node_budget]
        try:
            move = mate_in(board, n, budget)
        except Aborted:
            return "TIMEOUT"
        if move is not None:
            return n, move.uci()
    return "NONE"
