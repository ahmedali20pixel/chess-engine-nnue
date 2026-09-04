"""Iterative deepening alpha-beta negamax, a transposition table, quiescence search at
the leaves, and static-exchange-evaluation + killer move ordering. See docs/IDEAS.md for
why this shape.

Move generation is python-chess throughout (engine/movegen.py holds it to known perft
counts); engine/eval.py runs the trained network (engine/nn_eval.py). Everything here runs
on the one core the platform gives us -- no threads.
"""

import threading
import time
from collections.abc import Hashable

import chess

from engine.clock import budget_seconds
from engine.constants import INF, MATE, MAX_PLY, PIECE_VALUE
from engine.eval import evaluate_board
from engine.ordering import (
    KILLERS_CAPACITY,
    Killers,
    MoveKey,
    move_key,
    new_killers,
    order_captures,
    order_moves,
    record_killer,
)
from engine.see import see
from engine.tablebase import probe_move
from engine.tt import EXACT, LOWER, UPPER, TranspositionTable, key_of

CHECK_EVERY = 0xFF  # a power-of-two minus one, so the clock check is a cheap mask

# Delta pruning slack: a capture is skipped in quiescence only if even winning the
# victim outright plus this much positional swing couldn't reach alpha.
DELTA_MARGIN = 200


def _capture_gain(board: chess.Board, move: chess.Move) -> int:
    if board.is_en_passant(move):
        return int(PIECE_VALUE[chess.PAWN])
    victim = board.piece_type_at(move.to_square)
    return int(PIECE_VALUE[victim]) if victim is not None else 0

# We only ever see one FEN per call, never the game's move history, so python-chess's
# is_repetition() (which needs a continuous move stack) can't tell us when a move would
# repeat. Instead we remember, across our own calls in this game, which positions we've
# been asked about before and which moves we tried from each -- the same information
# docs/IDEAS.md points at. When we're clearly ahead and asked about a position again,
# repeating a move we already tried here is exactly the "shuffle a won game into a draw"
# failure mode, so it gets a small penalty rather than an outright ban (it may still be
# the only reasonable move).
REPETITION_GUARD_CP = 300
REPETITION_PENALTY_CP = 50

ASPIRATION_MARGIN = 40  # centipawns each side of the previous iteration's score
ASPIRATION_MAX = 320  # widen up to here, then fall back to the full window

NULL_MOVE_MIN_DEPTH = 3
NULL_MOVE_REDUCTION = 2
_NON_PAWN_TYPES = (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)


def _has_non_pawn_material(board: chess.Board, color: chess.Color) -> bool:
    return any(board.pieces_mask(piece_type, color) for piece_type in _NON_PAWN_TYPES)


MATE_THRESHOLD = MATE - MAX_PLY


def _tt_store_score(score: int, ply: int) -> int:
    """Rebase a mate score to be ply-independent before caching it: a mate score is
    only meaningful relative to the ply it was found at, but a TT entry can be read
    back at a different ply (a different iterative-deepening pass, or a genuine
    transposition), so the raw value must not be cached as-is."""
    if score >= MATE_THRESHOLD:
        return score + ply
    if score <= -MATE_THRESHOLD:
        return score - ply
    return score


def _tt_retrieve_score(score: int, ply: int) -> int:
    """Inverse of _tt_store_score: rebase a cached mate score to the current ply."""
    if score >= MATE_THRESHOLD:
        return score - ply
    if score <= -MATE_THRESHOLD:
        return score + ply
    return score


class TimeUp(Exception):
    pass


class Searcher:
    """Owns the state that should survive between get_move calls in the same game."""

    def __init__(self) -> None:
        self.tt = TranspositionTable()
        self.position_visits: dict[Hashable, set[MoveKey]] = {}
        # Set only while ponder() runs; checked alongside the clock so a background
        # search can be cut off within CHECK_EVERY nodes. choose_move never sets it.
        self._stop: threading.Event | None = None

    def _stopped(self) -> bool:
        return self._stop is not None and self._stop.is_set()

    def expected_reply(self, board: chess.Board) -> chess.Move | None:
        """The reply the transposition table predicts for `board` (the position after
        our move), if it holds one and it is legal. Used to pick what to ponder."""
        entry = self.tt.get(key_of(board))
        if entry is None or entry[3] is None:
            return None
        from_square, to_square, promotion = entry[3]
        move = chess.Move(from_square, to_square, promotion=promotion)
        return move if move in board.legal_moves else None

    def ponder(self, fen: str, stop: threading.Event) -> None:
        """Search `fen` with no clock until `stop` is set, filling the TT for a
        choose_move that may be asked about this exact position next. Never touches
        position_visits (no move is being chosen) and never prints per depth."""
        board = chess.Board(fen)
        if not any(board.legal_moves) or probe_move(board) is not None:
            return
        self._stop = stop
        nodes = [0]
        depth = 1
        previous: int | None = None
        started = time.monotonic()
        try:
            while depth <= MAX_PLY and not stop.is_set():
                score, _ = self._search_root(
                    board, depth, float("inf"), nodes, new_killers(), set(), previous
                )
                previous = score
                if abs(score) >= MATE - MAX_PLY:
                    break
                depth += 1
        except TimeUp:
            depth -= 1
        finally:
            self._stop = None
        print(
            f"ponder depth={depth} nodes={nodes[0]} time={time.monotonic() - started:.2f}s",
            flush=True,
        )

    def choose_move(self, fen: str, time_left_ms: int) -> str:
        board = chess.Board(fen)
        moves = list(board.legal_moves)
        if len(moves) == 1:
            return moves[0].uci()

        # Checked before anything else, including the repetition guard: a tablebase hit
        # is a provably correct move, not a heuristic preference, so it always wins.
        tablebase_move = probe_move(board)
        if tablebase_move is not None:
            print(f"tablebase move={tablebase_move.uci()}", flush=True)
            return tablebase_move.uci()

        position_key = key_of(board)
        avoid: set[MoveKey] = set()
        if evaluate_board(board) >= REPETITION_GUARD_CP:
            avoid = self.position_visits.get(position_key, set())

        best_move = _order_by_material(board, moves)[0]
        budget_s = budget_seconds(time_left_ms, board, len(moves))
        if budget_s <= 0:
            return best_move.uci()

        deadline = time.monotonic() + budget_s
        nodes = [0]
        depth = 1
        started = time.monotonic()
        previous: int | None = None
        try:
            while depth <= MAX_PLY:
                killers = new_killers()
                score, move = self._search_root(
                    board, depth, deadline, nodes, killers, avoid, previous
                )
                best_move = move
                previous = score
                if abs(score) >= MATE - MAX_PLY:
                    break
                depth += 1
        except TimeUp:
            depth -= 1

        chosen_key = move_key(best_move)
        assert chosen_key is not None  # best_move is always a real move, never None
        self.position_visits.setdefault(position_key, set()).add(chosen_key)

        elapsed = max(time.monotonic() - started, 1e-6)
        print(
            f"depth={depth} nodes={nodes[0]} time={elapsed:.2f}s "
            f"nps={nodes[0] / elapsed:,.0f} move={best_move.uci()}",
            flush=True,
        )
        return best_move.uci()

    def _first_move_score(
        self,
        board: chess.Board,
        depth: int,
        previous: int | None,
        deadline: float,
        nodes: list[int],
        killers: Killers,
    ) -> int:
        """Aspiration window for the first root move: the previous iteration's score
        is usually within a few dozen centipawns of this one, so a narrow window around
        it lets the whole principal variation cut earlier. If the score lands outside
        the window, widen on that side and search again -- never trust a bound as the
        answer. Mate scores and the first iteration use the full window."""
        if previous is None or abs(previous) >= MATE - MAX_PLY:
            return -self._negamax(board, depth - 1, -INF, INF, 1, deadline, nodes, killers)
        margin = ASPIRATION_MARGIN
        lower, upper = previous - margin, previous + margin
        while True:
            score = -self._negamax(board, depth - 1, -upper, -lower, 1, deadline, nodes, killers)
            if score <= lower:
                lower = -INF if margin >= ASPIRATION_MAX else lower - margin * 2
            elif score >= upper:
                upper = INF if margin >= ASPIRATION_MAX else upper + margin * 2
            else:
                return score
            margin *= 2
            if lower == -INF and upper == INF:
                return -self._negamax(board, depth - 1, -INF, INF, 1, deadline, nodes, killers)

    def _search_root(
        self,
        board: chess.Board,
        depth: int,
        deadline: float,
        nodes: list[int],
        killers: Killers,
        avoid: set[MoveKey],
        previous: int | None = None,
    ) -> tuple[int, chess.Move]:
        moves = list(board.legal_moves)
        key = key_of(board)
        entry = self.tt.get(key)
        tt_move = entry[3] if entry is not None else None
        ordered = order_moves(board, moves, tt_move, killers[0])

        # Principal-variation search at the root. The first move gets the full window;
        # every later move is first asked the cheap question "can you beat the best so
        # far?" on a null window, and only a move that says yes is re-searched with the
        # full window to get its true score. The old version searched every root move
        # with (-INF, INF) so that all of them had exact scores -- which meant no
        # pruning at all between root siblings. Exact scores for the losers are not
        # needed: a move that fails low is never chosen, so its bound is enough. Ties
        # therefore go to the first move that reached the score (ordering's choice),
        # not a random pick among moves that never proved themselves.
        alpha = -INF
        best_score = -INF
        best_move = ordered[0]
        for index, move in enumerate(ordered):
            # The repetition penalty only steers which move we pick, never the score we
            # cache (this position's true value doesn't change because we've been asked
            # about it before); it is applied by raising the bar this move has to clear.
            penalty = REPETITION_PENALTY_CP if move_key(move) in avoid else 0
            board.push(move)
            try:
                if index == 0:
                    score = self._first_move_score(board, depth, previous, deadline, nodes, killers)
                else:
                    bar = alpha + penalty
                    score = -self._negamax(
                        board, depth - 1, -bar - 1, -bar, 1, deadline, nodes, killers
                    )
                    if score > bar:
                        score = -self._negamax(
                            board, depth - 1, -INF, -bar, 1, deadline, nodes, killers
                        )
            finally:
                board.pop()
            score -= penalty
            if score > best_score:
                best_score = score
                best_move = move
            if score > alpha:
                alpha = score
        # _search_root is always ply 0, so this rebase is a no-op in practice -- applied
        # anyway so every TT write goes through the same ply-independent convention.
        self.tt.store(key, (depth, _tt_store_score(best_score, 0), EXACT, move_key(best_move)))
        return best_score, best_move

    def _negamax(
        self,
        board: chess.Board,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        deadline: float,
        nodes: list[int],
        killers: Killers,
    ) -> int:
        nodes[0] += 1
        if nodes[0] & CHECK_EVERY == 0 and (time.monotonic() > deadline or self._stopped()):
            raise TimeUp
        if board.halfmove_clock >= 100:
            return 0

        key = key_of(board)
        entry = self.tt.get(key)
        tt_move = None
        if entry is not None:
            tt_depth, tt_score, tt_flag, tt_move = entry
            tt_score = _tt_retrieve_score(tt_score, ply)
            if tt_depth >= depth:
                if tt_flag == EXACT:
                    return tt_score
                if tt_flag == LOWER and tt_score >= beta:
                    return tt_score
                if tt_flag == UPPER and tt_score <= alpha:
                    return tt_score

        in_check = board.is_check()

        # Null-move pruning: if we handed the opponent a free tempo (skipped our move
        # entirely) and they *still* can't get their score up to beta, our real move
        # options can only do better, so the whole subtree is safely prunable. Guarded
        # hard against zugzwang, where a free pass can be worth more than any real move
        # exists (king-and-pawn endgames especially): only tried with non-pawn material
        # on the board, never in check (a "pass" while in check isn't a real position),
        # never two in a row (checked via the move stack, not a threaded parameter, to
        # keep every other call site untouched), and only with real depth to spare.
        if (
            depth >= NULL_MOVE_MIN_DEPTH
            and not in_check
            and (not board.move_stack or board.move_stack[-1] != chess.Move.null())
            and _has_non_pawn_material(board, board.turn)
        ):
            board.push(chess.Move.null())
            null_score = -self._negamax(
                board,
                depth - 1 - NULL_MOVE_REDUCTION,
                -beta,
                -beta + 1,
                ply + 1,
                deadline,
                nodes,
                killers,
            )
            board.pop()
            if null_score >= beta:
                return null_score

        moves = list(board.legal_moves)
        if not moves:
            return -MATE + ply if in_check else 0
        if in_check and ply + 1 < KILLERS_CAPACITY:
            # A forcing check sequence shouldn't get cut off right where it matters --
            # search one ply deeper rather than letting quiescence (captures only) take
            # over while a king is still being chased. Self-limiting in practice (once
            # the checks stop, so does the extension). The capacity guard is a hard
            # backstop, not a practical concern: the killers table is indexed by ply,
            # extensions can push ply past the nominal search depth, and indexing past
            # the table's bounds would crash the agent -- unreachable in any real game,
            # but "crashes on some contrived worst case" isn't a risk worth taking here.
            depth += 1
        if depth <= 0:
            return self._quiescence(board, alpha, beta, ply, deadline, nodes)

        ordered = order_moves(board, moves, tt_move, killers[ply])
        original_alpha = alpha
        best_score = -INF
        best_move = ordered[0]
        for move in ordered:
            board.push(move)
            score = -self._negamax(
                board, depth - 1, -beta, -alpha, ply + 1, deadline, nodes, killers
            )
            board.pop()
            if score > best_score:
                best_score = score
                best_move = move
            if best_score > alpha:
                alpha = best_score
            if alpha >= beta:
                if not board.is_capture(move):
                    record_killer(killers, ply, move)
                break

        flag = EXACT
        if best_score <= original_alpha:
            flag = UPPER
        elif best_score >= beta:
            flag = LOWER
        self.tt.store(key, (depth, _tt_store_score(best_score, ply), flag, move_key(best_move)))
        return best_score

    def _quiescence(
        self,
        board: chess.Board,
        alpha: int,
        beta: int,
        ply: int,
        deadline: float,
        nodes: list[int],
    ) -> int:
        nodes[0] += 1
        if nodes[0] & CHECK_EVERY == 0 and (time.monotonic() > deadline or self._stopped()):
            raise TimeUp

        if board.is_check():
            # Can't stand pat while in check: a static eval means nothing if the reply to
            # check is forced, so search every evasion, not just captures.
            moves = list(board.legal_moves)
            if not moves:
                return -MATE + ply
            ordered = order_captures(board, moves)
        else:
            stand_pat = evaluate_board(board)
            if stand_pat >= beta:
                return stand_pat
            if stand_pat > alpha:
                alpha = stand_pat
            captures = list(board.generate_legal_captures())
            if not captures:
                return alpha
            # Quiescence exists to settle material, so a capture that SEE says loses
            # material outright (a rook taking a defended pawn) is noise: searching it
            # costs a subtree and can only lower the score below stand-pat. Skip those,
            # and skip captures whose best-case gain still can't lift stand-pat back to
            # alpha (delta pruning). Promotions are always kept -- their gain isn't the
            # victim's value. This is the first place SEE decides anything rather than
            # just ordering; the live-loss corpus and tactical suite guard it.
            scored: list[tuple[int, chess.Move]] = []
            for capture in captures:
                if capture.promotion is None:
                    exchange = see(board, capture)
                    if exchange < 0:
                        continue
                    if stand_pat + _capture_gain(board, capture) + DELTA_MARGIN < alpha:
                        continue
                    scored.append((exchange, capture))
                else:
                    scored.append((INF, capture))
            scored.sort(key=lambda item: item[0], reverse=True)
            ordered = [capture for _, capture in scored]

        for move in ordered:
            board.push(move)
            score = -self._quiescence(board, -beta, -alpha, ply + 1, deadline, nodes)
            board.pop()
            if score >= beta:
                return score
            if score > alpha:
                alpha = score
        return alpha


def _order_by_material(board: chess.Board, moves: list[chess.Move]) -> list[chess.Move]:
    """A one-ply material ordering: the pre-search default and the emergency fallback
    for when there is no time budget left to search at all."""
    scored = []
    for move in moves:
        board.push(move)
        scored.append((-evaluate_board(board), move))
        board.pop()
    scored.sort(key=lambda item: item[0], reverse=True)
    return [move for _, move in scored]
