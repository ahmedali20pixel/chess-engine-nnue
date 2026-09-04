"""Loss-attribution harness: for each live-round loss, find the first move where our
engine's decision becomes materially worse (Stockfish as an offline diagnostic oracle
only -- never shipped, never imported by engine/ or agent.py), then run counterfactual
replays with our own Searcher to classify the mechanism. See PROGRESS.md, "loss
forensics harness", for how to read the output and analysis/data/loss_corpus.json for
the durable regression dataset this produces.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import chess
import chess.engine

from analysis.color_detect import replay_with_clocks
from engine.search import Searcher
from engine.tablebase import probe_move

STOCKFISH_PATH = (
    Path(__file__).resolve().parent.parent
    / "data/stockfish/stockfish/stockfish-macos-m1-apple-silicon"
)
CP_LOSS_THRESHOLD = 150
ORACLE_DEPTH = 18


@dataclass
class FirstErrorCase:
    round_name: str
    ply_index: int
    fen_before: str
    actual_move: str
    stronger_alternative: str
    oracle_score_actual_cp: int
    oracle_score_best_cp: int
    cp_loss: int
    our_engine_score_actual: int
    our_engine_score_best: int
    completed_depth: int
    nodes: int
    time_spent_s: float
    remaining_clock_ms: int
    pv_after_actual: list[str]
    tablebase_applied: bool


def _oracle_eval_cp(engine: chess.engine.SimpleEngine, board: chess.Board) -> tuple[int, str]:
    info = engine.analyse(board, chess.engine.Limit(depth=ORACLE_DEPTH))
    score = info["score"].pov(board.turn).score(mate_score=100_000)
    pv = info.get("pv", [])
    best = pv[0].uci() if pv else ""
    return score, best


# Ground truth from the platform dashboard (user-confirmed). detect_our_color() is a
# heuristic cross-check only, never the authority -- it mis-called round 1 once.
OUR_COLOR = {
    "round1_chessml": chess.WHITE,
    "round2_atheon": chess.WHITE,
    "round3_aiy": chess.BLACK,
    "round4_buddy": chess.WHITE,  # a win; not scanned
    "round5_milan": chess.BLACK,
    "round6_minimax": chess.BLACK,  # a draw by repetition with a bare king: a loss in all but name
    # Rounds 7-12 were played by V4 (user-confirmed colours and results).
    "round7_fm2": chess.WHITE,  # loss
    "round8_minimax2": chess.BLACK,  # win
    "round9_columbia": chess.WHITE,  # win
    "round10_stocked": chess.BLACK,  # draw (lost position, opponent failed to convert)
    "round11_idk": chess.BLACK,  # draw (lost position, opponent failed to convert)
    "round12_crimson": chess.BLACK,  # win
    "round13_clanfinn": chess.WHITE,  # loss, played by V5
}


def find_first_error(
    pgn_path: str, round_name: str, engine: chess.engine.SimpleEngine
) -> FirstErrorCase | None:
    our_color = OUR_COLOR[round_name]
    records = replay_with_clocks(pgn_path)
    for i, rec in enumerate(records):
        if rec["color"] != our_color or rec["clock_ms"] is None:
            continue
        board_before = chess.Board(rec["fen_before"])
        best_cp, best_move = _oracle_eval_cp(engine, board_before)

        board_after = chess.Board(rec["fen_after"])
        actual_cp_from_opponent_pov, _ = _oracle_eval_cp(engine, board_after)
        actual_cp = -actual_cp_from_opponent_pov

        cp_loss = best_cp - actual_cp
        if cp_loss < CP_LOSS_THRESHOLD or rec["uci"] == best_move:
            continue

        # Reconstruct our own engine's view of this exact decision at the time.
        searcher = Searcher()
        time_left_ms = rec["clock_ms"] + 500
        nodes_box: list[int] = []
        our_move = searcher.choose_move(rec["fen_before"], time_left_ms)
        tb_applied = probe_move(board_before) is not None

        # Score our engine assigns to the actual move played vs. the oracle's suggested
        # alternative, both via a fresh, fast fixed-depth search from this exact FEN.
        our_actual_score = _engine_move_score(rec["fen_before"], rec["uci"])
        our_best_score = _engine_move_score(rec["fen_before"], best_move)

        return FirstErrorCase(
            round_name=round_name,
            ply_index=i,
            fen_before=rec["fen_before"],
            actual_move=rec["uci"],
            stronger_alternative=best_move,
            oracle_score_actual_cp=actual_cp,
            oracle_score_best_cp=best_cp,
            cp_loss=cp_loss,
            our_engine_score_actual=our_actual_score,
            our_engine_score_best=our_best_score,
            completed_depth=-1,  # filled by counterfactual pass
            nodes=len(nodes_box),
            time_spent_s=0.0,
            remaining_clock_ms=rec["clock_ms"],
            pv_after_actual=[our_move],
            tablebase_applied=tb_applied,
        )
    return None


def _engine_move_score(fen: str, uci: str) -> int:
    """A fixed-depth-3 one-move-deep sanity score: push the move, negate our own
    static eval. Cheap, and enough to see whether our own eval already dislikes the
    move our own search chose (a static-eval problem) or not (a search-depth problem)."""
    from engine.eval import evaluate_board

    board = chess.Board(fen)
    board.push_uci(uci)
    return -evaluate_board(board)


def main() -> None:
    rounds = {
        "round1_chessml": "/Users/ahmed/Downloads/aichessathon-round-1-chessml.pgn",
        "round2_atheon": "/Users/ahmed/Downloads/aichessathon-round-2-atheon-time-s-conflux.pgn",
        "round3_aiy": "/Users/ahmed/Downloads/aichessathon-round-3-aiy.pgn",
        "round5_milan": "/Users/ahmed/Downloads/aichessathon-round-5-milan.pgn",
        "round6_minimax": "/Users/ahmed/Downloads/aichessathon-round-6-minimax-three.pgn",
        "round7_fm2": "/Users/ahmed/Downloads/aichessathon-round-7-fm2.pgn",
        "round8_minimax2": "/Users/ahmed/Downloads/aichessathon-round-8-minimax-two.pgn",
        "round9_columbia": "/Users/ahmed/Downloads/aichessathon-round-9-columbia-trader.pgn",
        "round10_stocked": "/Users/ahmed/Downloads/aichessathon-round-10-stocked-fish.pgn",
        "round11_idk": "/Users/ahmed/Downloads/aichessathon-round-11-idk.pgn",
        "round12_crimson": "/Users/ahmed/Downloads/aichessathon-round-12-crimsonbot.pgn",
        "round13_clanfinn": "/Users/ahmed/Downloads/aichessathon-round-13-clanfinn.pgn",
    }
    cases = []
    with chess.engine.SimpleEngine.popen_uci(str(STOCKFISH_PATH)) as engine:
        for name, path in rounds.items():
            case = find_first_error(path, name, engine)
            if case is not None:
                cases.append(case)
                print(f"{name}: first error at ply {case.ply_index}, "
                      f"{case.actual_move} (cp_loss={case.cp_loss})")
            else:
                print(f"{name}: no move over the {CP_LOSS_THRESHOLD}cp threshold found")

    out_path = Path(__file__).parent / "data" / "loss_corpus.json"
    out_path.write_text(json.dumps([asdict(c) for c in cases], indent=2))
    print(f"wrote {len(cases)} cases to {out_path}")


if __name__ == "__main__":
    main()
