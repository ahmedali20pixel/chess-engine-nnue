"""The V7 search (engine/search.py) ported onto the numba bitboard core: iterative
deepening, root principal-variation search with aspiration windows, alpha-beta with a
transposition table, null-move pruning, check extensions, quiescence with SEE and
delta pruning, killer ordering, the game-history repetition guard, and the pondering
stop flag. Decision logic is unchanged on purpose -- the port is judged first by
returning the same move and score as engine/search.py at every fixed depth, then by
how much deeper it gets in the same time.

Positions are bitboard.position.Position objects; moves are ints (see bitboard/core.py).
python-chess appears only at get_move's FEN parse and inside the tablebase bridge."""

from __future__ import annotations

import os
import threading
import time

import numpy as np

from bitboard import core
from bitboard.position import Position, move_uci
from engine.constants import INF, MATE, MAX_PLY, PIECE_VALUE
from engine_bb import negamax_nb, network
from engine_bb.clock import budget_seconds
from engine_bb.eval import evaluate_position, evaluate_state
from engine_bb.ordering import (
    KILLERS_CAPACITY,
    NO_MOVE,
    Killers,
    is_capture,
    new_killers,
    record_killer,
)
from engine_bb.ordering_nb import (
    order_captures_array,
    order_moves_array,
    order_moves_history,
)
from engine_bb.qsearch_nb import quiescence as compiled_quiescence
from engine_bb.see import see
from engine_bb.tablebase import probe_move
from engine_bb.tt import EXACT, LOWER, UPPER, TranspositionTable

CHECK_EVERY = 0xFF
DELTA_MARGIN = 200
REPETITION_GUARD_CP = 300
REPETITION_PENALTY_CP = 50
NULL_MOVE_MIN_DEPTH = 3
NULL_MOVE_REDUCTION = 2
ASPIRATION_MARGIN = 40
ASPIRATION_MAX = 320
MATE_THRESHOLD = MATE - MAX_PLY
COMPILED_QUIESCENCE = True  # False = the Python _quiescence below (kept for equivalence tests)
# The whole tree below the root in numba (negamax_nb). The Python _negamax stays for the
# equivalence tests; the compiled path is judged by corpus, tactics and arena.
COMPILED_NEGAMAX = os.environ.get("AICHESS_PY_NEGAMAX") != "1"
# Search Engineer's retest at depth 5-7 (both failed on the python-chess engine at depth
# 3-5). LMR and futility are on by default since V9 (LMR +14 =5 -6 vs V8; futility
# neutral at 0.57x nodes, PROGRESS.md); set the flag to "0" to switch one off. History
# stays off (0.93x, no arena case). The equivalence tests switch both off themselves.
LMR = os.environ.get("AICHESS_LMR", "1") == "1"
HISTORY = os.environ.get("AICHESS_HISTORY") == "1"
FUTILITY = os.environ.get("AICHESS_FUTILITY", "1") == "1"
# In-tree repetition detection (search path + this game's root positions) scores a
# repeated position as a draw; candidate, flag "0" switches it off.
REPETITION = os.environ.get("AICHESS_REPETITION", "1") == "1"
LMR_MIN_DEPTH = 3
LMR_FULL_DEPTH_MOVES = 3
_EXTRA = np.zeros(12, dtype=np.int64)


def _tt_store_score(score: int, ply: int) -> int:
    if score >= MATE_THRESHOLD:
        return score + ply
    if score <= -MATE_THRESHOLD:
        return score - ply
    return score


def _tt_retrieve_score(score: int, ply: int) -> int:
    if score >= MATE_THRESHOLD:
        return score - ply
    if score <= -MATE_THRESHOLD:
        return score + ply
    return score


def _capture_gain(state: np.ndarray, move: int) -> int:
    if core.move_flags(move) & core.FLAG_EP:
        return int(PIECE_VALUE[1])
    victim = core.piece_on(state, core.move_to(move))
    return int(PIECE_VALUE[victim % 6 + 1]) if victim != core.NO_PIECE else 0


class TimeUp(Exception):
    pass


class Searcher:
    """Owns the state that should survive between get_move calls in the same game."""

    def __init__(self) -> None:
        self.tt = TranspositionTable()
        self.position_visits: dict[int, set[int]] = {}
        self._stop: threading.Event | None = None
        self.history = np.zeros((2, 64, 64), dtype=np.int64)
        # Compiled-search state: array TT, killers, per-ply move buffers, abort flag.
        self.tt_arrays = negamax_nb.new_tables()
        self.killers_nb = np.zeros((KILLERS_CAPACITY, 2), dtype=np.int32)
        self.moves_stack = np.zeros((128, core.MAX_MOVES), dtype=np.int64)
        self.abort = np.zeros(1, dtype=np.int64)
        self.path_keys = np.zeros(MAX_PLY + 8, dtype=np.uint64)
        self.game_keys = np.zeros(1024, dtype=np.uint64)
        self.game_n = 0

    def _stopped(self) -> bool:
        return self._stop is not None and self._stop.is_set()

    def request_stop(self) -> None:
        """Ask a running search (Python or compiled, on any thread) to stop now."""
        self.abort[0] = 1
        if self._stop is not None:
            self._stop.set()

    # ------------------------------------------------------------ pondering

    def expected_reply(self, position: Position) -> int:
        entry = self.tt.get(position.transposition_key())
        if entry is None or entry[3] == NO_MOVE:
            return NO_MOVE
        move = entry[3]
        return move if move in position.legal_moves() else NO_MOVE

    def ponder(self, fen: str, stop: threading.Event) -> None:
        position = Position(fen)
        if not position.legal_moves() or probe_move(position) != NO_MOVE:
            return
        self._stop = stop
        self.abort[0] = 0
        self.path_keys[0] = np.uint64(position.transposition_key())
        nodes = [0]
        depth = 1
        previous: int | None = None
        started = time.monotonic()
        try:
            while depth <= MAX_PLY and not stop.is_set():
                score, _ = self._search_root(
                    position, depth, float("inf"), nodes, new_killers(), set(), previous
                )
                previous = score
                if abs(score) >= MATE - MAX_PLY:
                    break
                depth += 1
        except TimeUp:
            depth -= 1
        finally:
            self._stop = None
            self.abort[0] = 0
        print(
            f"ponder depth={depth} nodes={nodes[0]} time={time.monotonic() - started:.2f}s",
            flush=True,
        )

    # ---------------------------------------------------------------- root

    def choose_move(self, fen: str, time_left_ms: int) -> str:
        position = Position(fen)
        moves = position.legal_moves()
        if len(moves) == 1:
            return move_uci(moves[0])

        tablebase_move = probe_move(position)
        if tablebase_move != NO_MOVE:
            print(f"tablebase move={move_uci(tablebase_move)}", flush=True)
            return move_uci(tablebase_move)

        position_key = position.transposition_key()
        self._record_root(position)
        avoid: set[int] = set()
        if evaluate_state(position.state) >= REPETITION_GUARD_CP:
            avoid = self.position_visits.get(position_key, set())

        best_move = _order_by_material(position, moves)[0]
        budget_s = budget_seconds(time_left_ms, position.state, len(moves), position.is_check())
        if budget_s <= 0:
            return move_uci(best_move)

        deadline = time.monotonic() + budget_s
        nodes = [0]
        depth = 1
        started = time.monotonic()
        previous: int | None = None
        self.history[:] = 0
        self.killers_nb[:] = 0
        self.abort[0] = 0
        timer = threading.Timer(budget_s, self._set_abort)
        timer.daemon = True
        timer.start()
        try:
            while depth <= MAX_PLY:
                killers = new_killers()
                score, move = self._search_root(
                    position, depth, deadline, nodes, killers, avoid, previous
                )
                best_move = move
                previous = score
                if abs(score) >= MATE - MAX_PLY:
                    break
                depth += 1
        except TimeUp:
            depth -= 1
        finally:
            timer.cancel()
            self.abort[0] = 0

        self.position_visits.setdefault(position_key, set()).add(best_move)
        elapsed = max(time.monotonic() - started, 1e-6)
        print(
            f"depth={depth} nodes={nodes[0]} time={elapsed:.2f}s "
            f"nps={nodes[0] / elapsed:,.0f} move={move_uci(best_move)}",
            flush=True,
        )
        return move_uci(best_move)

    def _set_abort(self) -> None:
        self.abort[0] = 1

    def _record_root(self, position: Position) -> None:
        """Root positions of this game since the last irreversible move, oldest first;
        the current root also seeds the search path at ply 0."""
        key = np.uint64(position.transposition_key())
        if int(position.state[15]) == 0 or self.game_n >= self.game_keys.shape[0]:
            self.game_n = 0
        if self.game_n == 0 or self.game_keys[self.game_n - 1] != key:
            self.game_keys[self.game_n] = key
            self.game_n += 1
        self.path_keys[0] = key

    def _child_score(
        self,
        position: Position,
        depth: int,
        alpha: int,
        beta: int,
        deadline: float,
        nodes: list[int],
        killers: Killers,
    ) -> int:
        """Score of the position after a root move (mover's perspective at ply 1),
        through the compiled tree or the Python one."""
        if not COMPILED_NEGAMAX:
            return self._negamax(position, depth, alpha, beta, 1, deadline, nodes, killers)
        counter = np.zeros(1, dtype=np.int64)
        score = negamax_nb.negamax(
            position.state, position.undo, position.acc, position.acc_stack, depth, alpha,
            beta, 1, counter, self.abort, self.tt_arrays, self.killers_nb, self.history,
            (network.W1T, network.W2, network.B2, network.W3, network.B3),
            network.CORRECTION_WEIGHT, network.EXTENDED, network.CAP, _EXTRA,
            position.qmoves, position.qkeys, self.moves_stack, LMR, HISTORY, FUTILITY,
            self.path_keys, self.game_keys, self.game_n, REPETITION,
        )
        nodes[0] += int(counter[0])
        if score == negamax_nb.ABORTED or score == -negamax_nb.ABORTED:
            raise TimeUp
        return score

    def _first_move_score(
        self,
        position: Position,
        depth: int,
        previous: int | None,
        deadline: float,
        nodes: list[int],
        killers: Killers,
    ) -> int:
        if previous is None or abs(previous) >= MATE - MAX_PLY:
            return -self._child_score(position, depth - 1, -INF, INF, deadline, nodes, killers)
        margin = ASPIRATION_MARGIN
        lower, upper = previous - margin, previous + margin
        while True:
            score = -self._child_score(
                position, depth - 1, -upper, -lower, deadline, nodes, killers
            )
            if score <= lower:
                lower = -INF if margin >= ASPIRATION_MAX else lower - margin * 2
            elif score >= upper:
                upper = INF if margin >= ASPIRATION_MAX else upper + margin * 2
            else:
                return score
            margin *= 2
            if lower == -INF and upper == INF:
                return -self._child_score(position, depth - 1, -INF, INF, deadline, nodes, killers)

    def _search_root(
        self,
        position: Position,
        depth: int,
        deadline: float,
        nodes: list[int],
        killers: Killers,
        avoid: set[int],
        previous: int | None = None,
    ) -> tuple[int, int]:
        moves, n = position.legal_moves_array()
        key = position.transposition_key()
        entry = self.tt.get(key)
        tt_move = entry[3] if entry is not None else NO_MOVE
        ordered = order_moves_array(
            position.state, moves, n, tt_move, killers[0][0], killers[0][1]
        ).tolist()

        alpha = -INF
        best_score = -INF
        best_move = ordered[0]
        for index, move in enumerate(ordered):
            penalty = REPETITION_PENALTY_CP if move in avoid else 0
            position.push(move)
            try:
                if index == 0:
                    score = self._first_move_score(
                        position, depth, previous, deadline, nodes, killers
                    )
                else:
                    bar = alpha + penalty
                    score = -self._child_score(
                        position, depth - 1, -bar - 1, -bar, deadline, nodes, killers
                    )
                    if score > bar:
                        score = -self._child_score(
                            position, depth - 1, -INF, -bar, deadline, nodes, killers
                        )
            finally:
                position.pop()
            score -= penalty
            if score > best_score:
                best_score = score
                best_move = move
            if score > alpha:
                alpha = score
        self.tt.store(key, (depth, _tt_store_score(best_score, 0), EXACT, best_move))
        if COMPILED_NEGAMAX:
            negamax_nb.tt_store(
                self.tt_arrays, np.uint64(key), depth, _tt_store_score(best_score, 0), EXACT,
                best_move,
            )
        return best_score, best_move

    # ------------------------------------------------------------- negamax

    def _negamax(
        self,
        position: Position,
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
        state = position.state
        if int(state[15]) >= 100:
            return 0

        key = position.transposition_key()
        entry = self.tt.get(key)
        tt_move = NO_MOVE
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

        in_check = position.is_check()

        if (
            depth >= NULL_MOVE_MIN_DEPTH
            and not in_check
            and not core.last_was_null(state, position.undo)
            and core.non_pawn_material(state, int(state[12])) > 0
        ):
            core.make_null(state, position.undo)
            try:
                null_score = -self._negamax(
                    position,
                    depth - 1 - NULL_MOVE_REDUCTION,
                    -beta,
                    -beta + 1,
                    ply + 1,
                    deadline,
                    nodes,
                    killers,
                )
            finally:
                core.unmake_null(state, position.undo)
            if null_score >= beta:
                return null_score

        moves, n = position.legal_moves_array()
        if n == 0:
            return -MATE + ply if in_check else 0
        if in_check and ply + 1 < KILLERS_CAPACITY:
            depth += 1
        if depth <= 0:
            if COMPILED_QUIESCENCE:
                counter = np.zeros(1, dtype=np.int64)
                score = compiled_quiescence(
                    state, position.undo, position.acc, position.acc_stack,
                    alpha, beta, ply, counter,
                    (network.W1T, network.W2, network.B2, network.W3, network.B3),
                    network.CORRECTION_WEIGHT, position.qmoves, position.qkeys,
                    network.EXTENDED, network.CAP, _EXTRA, self.abort,
                )
                nodes[0] += int(counter[0])
                return score
            return self._quiescence(position, alpha, beta, ply, deadline, nodes)

        killer_pair = killers[ply]
        if HISTORY:
            ordered = order_moves_history(
                state, moves, n, tt_move, killer_pair[0], killer_pair[1], self.history
            ).tolist()
        else:
            ordered = order_moves_array(
                state, moves, n, tt_move, killer_pair[0], killer_pair[1]
            ).tolist()
        original_alpha = alpha
        best_score = -INF
        best_move = ordered[0]
        for index, move in enumerate(ordered):
            reduce = (
                LMR
                and depth >= LMR_MIN_DEPTH
                and index >= LMR_FULL_DEPTH_MOVES
                and not in_check
                and core.move_promo(move) == 0
                and not is_capture(move)
                and not position.gives_check(move)
            )
            position.push(move)
            try:
                if reduce:
                    score = -self._negamax(
                        position, depth - 2, -alpha - 1, -alpha, ply + 1, deadline, nodes, killers
                    )
                    if score > alpha:
                        score = -self._negamax(
                            position, depth - 1, -beta, -alpha, ply + 1, deadline, nodes, killers
                        )
                else:
                    score = -self._negamax(
                        position, depth - 1, -beta, -alpha, ply + 1, deadline, nodes, killers
                    )
            finally:
                position.pop()
            if score > best_score:
                best_score = score
                best_move = move
            if best_score > alpha:
                alpha = best_score
            if alpha >= beta:
                if not is_capture(move):
                    record_killer(killers, ply, move)
                    if HISTORY:
                        side = int(state[12])
                        frm, to = core.move_from(move), core.move_to(move)
                        self.history[side, frm, to] += depth * depth
                break

        flag = EXACT
        if best_score <= original_alpha:
            flag = UPPER
        elif best_score >= beta:
            flag = LOWER
        self.tt.store(key, (depth, _tt_store_score(best_score, ply), flag, best_move))
        return best_score

    # ---------------------------------------------------------- quiescence

    def _quiescence(
        self,
        position: Position,
        alpha: int,
        beta: int,
        ply: int,
        deadline: float,
        nodes: list[int],
    ) -> int:
        nodes[0] += 1
        if nodes[0] & CHECK_EVERY == 0 and (time.monotonic() > deadline or self._stopped()):
            raise TimeUp
        state = position.state

        if position.is_check():
            moves, n = position.legal_moves_array()
            if n == 0:
                return -MATE + ply
            ordered = order_captures_array(state, moves, n).tolist()
        else:
            stand_pat = evaluate_position(state, position.acc)
            if stand_pat >= beta:
                return stand_pat
            if stand_pat > alpha:
                alpha = stand_pat
            captures = position.legal_captures()
            if not captures:
                return alpha
            scored: list[tuple[int, int]] = []
            for capture in captures:
                if core.move_promo(capture) == 0:
                    exchange = see(state, capture)
                    if exchange < 0:
                        continue
                    if stand_pat + _capture_gain(state, capture) + DELTA_MARGIN < alpha:
                        continue
                    scored.append((exchange, capture))
                else:
                    scored.append((INF, capture))
            scored.sort(key=lambda item: item[0], reverse=True)
            ordered = [capture for _, capture in scored]

        for move in ordered:
            position.push(move)
            try:
                score = -self._quiescence(position, -beta, -alpha, ply + 1, deadline, nodes)
            finally:
                position.pop()
            if score >= beta:
                return score
            if score > alpha:
                alpha = score
        return alpha


def _order_by_material(position: Position, moves: list[int]) -> list[int]:
    scored = []
    for move in moves:
        position.push(move)
        scored.append((-evaluate_position(position.state, position.acc), move))
        position.pop()
    scored.sort(key=lambda item: item[0], reverse=True)
    return [move for _, move in scored]
