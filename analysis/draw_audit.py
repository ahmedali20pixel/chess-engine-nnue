"""Conversion audit: play paired games, keep the PGNs, and for every draw ask Stockfish
whether one side had a won position at some point in the last 30 plies. A draw from
+300 is a lost half-point, not a fair result; this measures how many of our draws are
that. Usage: draw_audit.py <agent_dir> <opponent_dir> <games> <base_ms> <inc_ms> <out.json>
Diagnostic only; nothing here ships.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import chess
import chess.engine
import chess.pgn

from analysis.loss_forensics import STOCKFISH_PATH
from harness.referee import play_match
from harness.sandbox import local

WON_THRESHOLD_CP = 300


def main() -> None:
    agent, opponent = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    games, base_ms, inc_ms = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    out_path = Path(sys.argv[6])
    records = []
    with chess.engine.SimpleEngine.popen_uci(str(STOCKFISH_PATH)) as oracle:
        for g in range(games):
            plays_white = g % 2 == 0
            white, black = (agent, opponent) if plays_white else (opponent, agent)
            outcome = play_match(local(white), local(black), base_ms, inc_ms)
            our_color = chess.WHITE if plays_white else chess.BLACK
            game = chess.pgn.read_game(io.StringIO(outcome.pgn))
            assert game is not None
            board = game.board()
            moves = list(game.mainline_moves())
            rec = {
                "game": g + 1, "we_are": "white" if plays_white else "black",
                "result": outcome.result, "termination": outcome.termination,
                "plies": len(moves), "pgn": outcome.pgn,
            }
            if outcome.result == "draw":
                # Stockfish eval from OUR side over the last 30 plies: was it ever won?
                evals = []
                for i, mv in enumerate(moves):
                    board.push(mv)
                    if i >= len(moves) - 30:
                        info = oracle.analyse(board, chess.engine.Limit(depth=14))
                        evals.append(info["score"].pov(our_color).score(mate_score=100000))
                rec["our_eval_last30_max"] = max(evals) if evals else None
                rec["our_eval_last30_min"] = min(evals) if evals else None
                rec["our_eval_final"] = evals[-1] if evals else None
                rec["thrown_win"] = bool(evals and max(evals) >= WON_THRESHOLD_CP)
                rec["thrown_by_opponent"] = bool(evals and min(evals) <= -WON_THRESHOLD_CP)
            records.append(rec)
            print(json.dumps({k: v for k, v in rec.items() if k != "pgn"}), flush=True)
    out_path.write_text(json.dumps(records, indent=1))


if __name__ == "__main__":
    main()
