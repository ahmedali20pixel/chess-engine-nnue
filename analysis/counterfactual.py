"""Counterfactual pass over analysis/data/loss_corpus.json: for each first-error
position, replay it with our own Searcher under (a) the original budget, 2x, 4x,
(b) fixed depths, (c) each risky heuristic disabled independently, (d) the game's
accumulated search state (TT/visits from replaying our earlier moves), and record
the Stockfish tactical continuation. Writes analysis/data/counterfactual.json.
Diagnostic only; nothing here ships.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import chess
import chess.engine

import engine.search as search_module
from analysis.color_detect import replay_with_clocks
from analysis.loss_forensics import OUR_COLOR, STOCKFISH_PATH
from engine.clock import budget_seconds
from engine.ordering import new_killers

DATA = Path(__file__).parent / "data"
ROUNDS = {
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
}


def search_with_budget_multiplier(fen: str, time_left_ms: int, mult: float) -> dict[str, Any]:
    original = search_module.budget_seconds
    search_module.budget_seconds = lambda t, b, n: original(t, b, n) * mult  # type: ignore[assignment]
    try:
        board = chess.Board(fen)
        budget = original(time_left_ms, board, len(list(board.legal_moves))) * mult
        t0 = time.monotonic()
        move = search_module.Searcher().choose_move(fen, time_left_ms)
        wall = round(time.monotonic() - t0, 2)
        return {"move": move, "budget_s": round(budget, 2), "wall_s": wall}
    finally:
        search_module.budget_seconds = original  # type: ignore[assignment]


def search_fixed_depths(
    fen: str, max_depth: int = 7, wall_cap_s: float = 90.0
) -> list[dict[str, Any]]:
    board = chess.Board(fen)
    searcher = search_module.Searcher()
    nodes = [0]
    deadline = time.monotonic() + wall_cap_s
    started = time.monotonic()
    out = []
    try:
        for depth in range(1, max_depth + 1):
            score, move = searcher._search_root(board, depth, deadline, nodes, new_killers(), set())
            out.append({"depth": depth, "move": move.uci(), "score": score,
                        "nodes": nodes[0], "t_s": round(time.monotonic() - started, 2)})
    except search_module.TimeUp:
        out.append({"depth": len(out) + 1, "move": None, "score": None, "nodes": nodes[0],
                    "t_s": round(time.monotonic() - started, 2), "note": "TimeUp"})
    return out


def _plain_order(board: chess.Board, moves: list, tt_move, killers) -> list:  # type: ignore[no-untyped-def]
    caps = [m for m in moves if board.is_capture(m)]
    quiets = [m for m in moves if not board.is_capture(m)]
    ordered = caps + quiets
    if tt_move is not None and tt_move in ordered:
        ordered.remove(tt_move)
        ordered.insert(0, tt_move)
    return ordered


def ablations(fen: str, time_left_ms: int) -> dict[str, str]:
    results = {}
    saved = {
        "NULL_MOVE_MIN_DEPTH": search_module.NULL_MOVE_MIN_DEPTH,
        "KILLERS_CAPACITY": search_module.KILLERS_CAPACITY,
        "order_moves": search_module.order_moves,
        "order_captures": search_module.order_captures,
    }
    try:
        search_module.NULL_MOVE_MIN_DEPTH = 999
        results["no_null_move"] = search_module.Searcher().choose_move(fen, time_left_ms)
        search_module.NULL_MOVE_MIN_DEPTH = saved["NULL_MOVE_MIN_DEPTH"]

        search_module.KILLERS_CAPACITY = 0  # disables the check extension's guard condition
        results["no_check_extension"] = search_module.Searcher().choose_move(fen, time_left_ms)
        search_module.KILLERS_CAPACITY = saved["KILLERS_CAPACITY"]

        search_module.order_moves = _plain_order  # type: ignore[assignment]
        search_module.order_captures = lambda b, m: list(m)  # type: ignore[assignment]
        results["no_see_ordering"] = search_module.Searcher().choose_move(fen, time_left_ms)
        search_module.order_moves = saved["order_moves"]  # type: ignore[assignment]
        search_module.order_captures = saved["order_captures"]  # type: ignore[assignment]
    finally:
        search_module.NULL_MOVE_MIN_DEPTH = saved["NULL_MOVE_MIN_DEPTH"]
        search_module.KILLERS_CAPACITY = saved["KILLERS_CAPACITY"]
        search_module.order_moves = saved["order_moves"]  # type: ignore[assignment]
        search_module.order_captures = saved["order_captures"]  # type: ignore[assignment]
    return results


def accumulated_state(round_name: str, ply_index: int) -> str:
    """Replay every one of OUR earlier moves in this game through one Searcher (so its
    TT and position_visits carry the real game's accumulated state), then ask it about
    the critical FEN. Compares against the fresh-Searcher result."""
    records = replay_with_clocks(ROUNDS[round_name])
    searcher = search_module.Searcher()
    for i, rec in enumerate(records):
        if rec["color"] != OUR_COLOR[round_name] or rec["clock_ms"] is None:
            continue
        if i >= ply_index:
            return searcher.choose_move(rec["fen_before"], rec["clock_ms"] + 500)
        searcher.choose_move(rec["fen_before"], rec["clock_ms"] + 500)
    raise AssertionError("ply not reached")


def oracle_line(engine: chess.engine.SimpleEngine, fen: str, actual: str) -> dict[str, Any]:
    board = chess.Board(fen)
    info = engine.analyse(board, chess.engine.Limit(depth=22), multipv=2)
    lines = []
    for entry in info:
        pv = entry.get("pv", [])
        lines.append({
            "score": entry["score"].pov(board.turn).score(mate_score=100000),
            "pv": board.variation_san(pv[:8]) if pv else "",
        })
    board.push_uci(actual)
    punish = engine.analyse(board, chess.engine.Limit(depth=22))
    pv = punish.get("pv", [])
    return {
        "best_lines": lines,
        "after_actual_score_for_us": -punish["score"].pov(board.turn).score(mate_score=100000),
        "punishing_line": board.variation_san(pv[:8]) if pv else "",
    }


def main() -> None:
    import sys

    only = set(sys.argv[1:])  # optional: restrict to these round names, merge into existing
    cases = json.loads((DATA / "loss_corpus.json").read_text())
    if only:
        cases = [c for c in cases if c["round_name"] in only]
    existing_path = DATA / "counterfactual.json"
    out: list[dict[str, Any]] = []
    if only and existing_path.exists():
        out = [r for r in json.loads(existing_path.read_text()) if r["round"] not in only]
    with chess.engine.SimpleEngine.popen_uci(str(STOCKFISH_PATH)) as engine:
        for case in cases:
            fen = case["fen_before"]
            tlm = case["remaining_clock_ms"] + 500
            board = chess.Board(fen)
            rec: dict[str, Any] = {
                "round": case["round_name"],
                "fen": fen,
                "actual": case["actual_move"],
                "oracle_best": case["stronger_alternative"],
                "cp_loss": case["cp_loss"],
                "time_left_ms": tlm,
                "original_budget_s": round(
                    budget_seconds(tlm, board, len(list(board.legal_moves))), 2
                ),
            }
            rec["budget_1x"] = search_with_budget_multiplier(fen, tlm, 1.0)
            rec["budget_2x"] = search_with_budget_multiplier(fen, tlm, 2.0)
            rec["budget_4x"] = search_with_budget_multiplier(fen, tlm, 4.0)
            rec["fixed_depths"] = search_fixed_depths(fen)
            rec["ablations"] = ablations(fen, tlm)
            rec["accumulated_state_move"] = accumulated_state(case["round_name"], case["ply_index"])
            rec["oracle"] = oracle_line(engine, fen, case["actual_move"])
            out.append(rec)
            print(json.dumps(rec, indent=1))
    (DATA / "counterfactual.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
