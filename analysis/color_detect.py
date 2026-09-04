"""Which color did we actually play in a given rated-round PGN?

The platform's PGN export never tags White/Black with names, and colour is assigned by
the platform per round, not chosen by us -- so it varies game to game and can't be
assumed. We *do* know our own per-move time-budget formula (engine/clock.py) exactly,
and it hard-caps spend at budget_seconds(time_left_ms, ...). An unknown opponent bot has
no reason to respect that specific formula. So: replay both colors' actual clock spends
against what our formula would have allowed at that exact remaining time, and the color
whose spends are consistently explained by our formula (spend <= predicted budget, most
of the time) is us.
"""

import chess
import chess.pgn

from engine.clock import budget_seconds


def _clock_ms(comment: str) -> int | None:
    if "%clk" not in comment:
        return None
    frag = comment.split("%clk")[1].strip().strip("]").strip()
    h, m, s = frag.split(":")
    return int((int(h) * 3600 + int(m) * 60 + float(s)) * 1000)


def replay_with_clocks(pgn_path: str) -> list[dict]:
    """Returns one record per ply: color, san, uci, fen_before, fen_after, clock_ms."""
    with open(pgn_path) as f:
        game = chess.pgn.read_game(f)
    assert game is not None
    board = game.board()
    records = []
    node = game
    while node.variations:
        next_node = node.variations[0]
        move = next_node.move
        fen_before = board.fen()
        color = board.turn
        san = board.san(move)
        board.push(move)
        clock_ms = _clock_ms(next_node.comment)
        records.append(
            {
                "color": chess.WHITE if color == chess.WHITE else chess.BLACK,
                "san": san,
                "uci": move.uci(),
                "fen_before": fen_before,
                "fen_after": board.fen(),
                "clock_ms": clock_ms,
            }
        )
        node = next_node
    return records


def _budget_violation_rates(records: list[dict]) -> dict:
    violations = {chess.WHITE: 0, chess.BLACK: 0}
    total = {chess.WHITE: 0, chess.BLACK: 0}
    prev_clock: dict[chess.Color, int | None] = {chess.WHITE: None, chess.BLACK: None}
    for rec in records:
        color = rec["color"]
        clock_after = rec["clock_ms"]
        if clock_after is None:
            continue
        before = prev_clock[color]
        if before is not None:
            board = chess.Board(rec["fen_before"])
            legal_count = len(list(board.legal_moves))
            predicted = budget_seconds(before, board, legal_count) * 1000
            spent = before - clock_after + 500  # ASSUMED_INCREMENT_MS credited back
            total[color] += 1
            # Generous slack: our own formula's *ceiling*, not an exact match -- a real
            # move can finish well under budget (mate found, one legal move, etc.), but
            # should essentially never exceed it by more than scheduling/GC noise.
            if spent > predicted + 400:
                violations[color] += 1
        prev_clock[color] = clock_after
    return {
        chess.WHITE: violations[chess.WHITE] / max(total[chess.WHITE], 1),
        chess.BLACK: violations[chess.BLACK] / max(total[chess.BLACK], 1),
    }


def _move_match_rates(records: list[dict], sample_stride: int = 6) -> dict:
    """Decisive tiebreak: replay a sample of each color's positions through our own
    Searcher at roughly the real remaining clock and see how often it independently
    picks the exact move actually played. A foreign engine matches by chance now and
    then; our own engine matches most of the time whenever the position isn't a coin
    flip between near-equal options."""
    from engine.search import Searcher

    matches = {chess.WHITE: [0, 0], chess.BLACK: [0, 0]}
    # Count per color, not per ply: plies alternate colors, so any even stride over the
    # raw ply index would sample only one side and silently report 0 for the other.
    seen = {chess.WHITE: 0, chess.BLACK: 0}
    for rec in records:
        color = rec["color"]
        seen[color] += 1
        if (seen[color] - 1) % sample_stride != 0 or rec["clock_ms"] is None:
            continue
        time_left_ms = rec["clock_ms"] + 1000
        move = Searcher().choose_move(rec["fen_before"], time_left_ms)
        matches[color][1] += 1
        if move == rec["uci"]:
            matches[color][0] += 1
    return {
        c: matches[c][0] / max(matches[c][1], 1) for c in (chess.WHITE, chess.BLACK)
    }


def detect_our_color(pgn_path: str) -> tuple[chess.Color, dict]:
    """Returns (our_color, diagnostics). Primary signal: which color's actual moves are
    independently reproduced by our own Searcher most often (decisive, but costs one
    search per sampled ply). Budget-conformance (cheap, no search) is reported alongside
    for cross-checking but only used to break an exact tie in the match rate."""
    records = replay_with_clocks(pgn_path)
    match_rates = _move_match_rates(records)
    violation_rates = _budget_violation_rates(records)

    if match_rates[chess.WHITE] != match_rates[chess.BLACK]:
        our_color = (
            chess.WHITE
            if match_rates[chess.WHITE] > match_rates[chess.BLACK]
            else chess.BLACK
        )
    else:
        our_color = (
            chess.WHITE
            if violation_rates[chess.WHITE] <= violation_rates[chess.BLACK]
            else chess.BLACK
        )
    diagnostics = {
        "white_move_match_rate": round(match_rates[chess.WHITE], 3),
        "black_move_match_rate": round(match_rates[chess.BLACK], 3),
        "white_violation_rate": round(violation_rates[chess.WHITE], 3),
        "black_violation_rate": round(violation_rates[chess.BLACK], 3),
    }
    return our_color, diagnostics


if __name__ == "__main__":
    import sys

    for path in sys.argv[1:]:
        color, diag = detect_our_color(path)
        print(path, "-> we are", "WHITE" if color == chess.WHITE else "BLACK", diag)
