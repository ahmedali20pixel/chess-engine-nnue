import sys
import time

sys.path.insert(0, "/Users/ahmed/aichessathon-starter")

import chess
from mate_solver import mate_in

from engine.eval import evaluate_board
from tests.engine_under_test import Searcher  # honours AICHESS_ENGINE=bb

MATE_POSITIONS = [
    ("mate2_ladder_rooks", "7k/8/8/8/8/8/8/RR4K1 w - - 0 1", 2),
    ("mate2_queen_box", "7k/8/6K1/8/8/8/8/6Q1 w - - 0 1", 2),
    ("mate2_double_rook_7th", "6k1/8/8/8/8/8/R4RPP/6K1 w - - 0 1", 2),
    ("mate2_queen_rook", "8/8/8/8/1k6/8/1K6/2QR4 w - - 0 1", 2),
    ("mate3_queen_edge", "8/8/8/8/1k6/8/1K6/3Q4 w - - 0 1", 3),
    ("mate3_two_rooks_a", "8/8/8/8/2k5/8/2K5/R3R3 w - - 0 1", 3),
    ("mate3_two_rooks_c", "8/8/8/8/3k4/8/3K4/R3R3 w - - 0 1", 3),
    ("mate4_queen_far", "8/8/8/8/k7/8/1K6/2Q5 w - - 0 1", 4),
]

MATERIAL_POSITIONS = [
    (
        "material_hanging_queen",
        "r1b1kbnr/pppp1ppp/2n5/4p1q1/4P3/3N1N2/PPPP1PPP/R1BQKB1R w KQkq - 0 1",
    ),
    ("material_two_queens_vs_king", "7k/8/8/8/8/3Q4/8/3QK3 w - - 0 1"),
    ("material_up_rook_bishop", "rnbqk3/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQq - 0 1"),
    ("material_hanging_rook", "4kb1r/ppp1pppp/2n2n2/r7/2N5/4P3/PPPP1PPP/R1BQKB1R w KQk - 0 1"),
]

TIME_BUDGET_MS = 120_000


def preserves_mate(board: chess.Board, n_remaining: int) -> tuple[bool, str]:
    if n_remaining == 0:
        return board.is_checkmate(), "checkmate" if board.is_checkmate() else "not checkmate"
    for reply in board.legal_moves:
        board.push(reply)
        sub = mate_in(board, n_remaining, [2_000_000])
        board.pop()
        if sub is None:
            return False, f"opponent has an escape: {reply.uci()}"
    return True, f"forces mate in {n_remaining} more move(s) against every reply"


print("=" * 100)
print("FORCED MATE POSITIONS")
print("=" * 100)
mate_pass = 0
for label, fen, n in MATE_POSITIONS:
    board = chess.Board(fen)
    static_eval = evaluate_board(board)
    searcher = Searcher()
    started = time.monotonic()
    move_uci = searcher.choose_move(fen, TIME_BUDGET_MS)
    elapsed = time.monotonic() - started

    move = chess.Move.from_uci(move_uci)
    legal = move in board.legal_moves
    ok = False
    detail = "ILLEGAL MOVE"
    if legal:
        board.push(move)
        ok, detail = preserves_mate(board, n - 1)
    status = "PASS" if legal and ok else "FAIL"
    if status == "PASS":
        mate_pass += 1
    print(
        f"[{status}] {label:24s} verified_mate_in={n}  static_eval={static_eval:+6d}  "
        f"engine_move={move_uci:6s} ({elapsed:.2f}s)  -> {detail}"
    )
print(f"\n{mate_pass}/{len(MATE_POSITIONS)} mate positions solved correctly\n")

print("=" * 100)
print("OVERWHELMING MATERIAL ADVANTAGE POSITIONS")
print("=" * 100)
for label, fen in MATERIAL_POSITIONS:
    board = chess.Board(fen)
    white_material = sum(
        {1: 100, 2: 320, 3: 330, 4: 500, 5: 900, 6: 0}[p.piece_type] * (1 if p.color else -1)
        for p in board.piece_map().values()
    )
    static_eval = evaluate_board(board)
    searcher = Searcher()
    started = time.monotonic()
    move_uci = searcher.choose_move(fen, TIME_BUDGET_MS)
    elapsed = time.monotonic() - started
    move = chess.Move.from_uci(move_uci)
    legal = move in board.legal_moves
    print(
        f"{label:28s} raw_material(white)={white_material:+5d}  "
        f"static_eval(white-to-move)={static_eval:+6d}  "
        f"engine_move={move_uci:6s} legal={legal} ({elapsed:.2f}s)"
    )
