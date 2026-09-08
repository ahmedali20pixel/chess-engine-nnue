"""The main alpha-beta search compiled with numba: transposition table as fixed
arrays, killers and history as arrays, null-move pruning, check extension, optional
late-move reductions, and the compiled quiescence at the leaves. The Python side keeps
the root (PVS + aspiration), iterative deepening and the clock; it hands each root
child to this function; a timer thread (or the ponder stop) raises an abort flag that
every node checks, and the iteration is discarded exactly as TimeUp did, so time
control keeps its previous semantics with the Python frame per node gone.

TT layout (all indexed by key & mask): tt_key uint64, tt_depth int16, tt_score int32,
tt_flag int8, tt_move int32. Replacement: always (the newest entry wins), which is the
simplest scheme and, at 2^20 entries, loses little at our node counts."""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from bitboard import core
from engine.constants import INF, MATE, MAX_PLY
from engine_bb import accumulator
from engine_bb.accumulator import forward_from_accumulator
from engine_bb.nn_eval_ext import forward_ext
from engine_bb.ordering_nb import order_moves_history
from engine_bb.qsearch_nb import quiescence
from engine_bb.see import see  # noqa: F401  (compiled dependency of ordering)

EXACT = 0
LOWER = 1
UPPER = 2
MATE_THRESHOLD = MATE - MAX_PLY
NULL_MOVE_MIN_DEPTH = 3
NULL_MOVE_REDUCTION = 2
# V9.2: one more ply of null-move reduction deep in the tree (+8 =9 -7 vs V9.1).
NULL_MOVE_DEEP_DEPTH = 6
LMR_MIN_DEPTH = 3
LMR_FULL_DEPTH_MOVES = 3


def _lmr_table() -> np.ndarray:
    """Reduction by (depth, move index): 1 near the leaves and for the first late moves,
    growing with the logs of both -- the usual shape (Stockfish-like slope 1/2.25)."""
    table = np.ones((64, 64), dtype=np.int64)
    for d in range(1, 64):
        for m in range(1, 64):
            table[d, m] = max(1, int(0.75 + math.log(d) * math.log(m) / 2.25))
    return table


LMR_TABLE = _lmr_table()
# Futility pruning at the last two plies: a quiet move that does not give check is not
# searched when the static eval plus a margin cannot reach alpha. Standard; gated.
FUTILITY_MARGIN_1 = 200
FUTILITY_MARGIN_2 = 450
# Reverse futility (static beta pruning): near the leaves, a static eval that beats
# beta by a depth-scaled margin is returned without searching. Standard; gated.
RFP_MAX_DEPTH = 3
RFP_MARGIN = 110
ABORTED = -INF - 1  # sentinel: abort flag seen, result invalid

TT_BITS = 22
TT_SIZE = 1 << TT_BITS
TT_MASK = TT_SIZE - 1


def new_tables() -> tuple[np.ndarray, ...]:
    return (
        np.zeros(TT_SIZE, dtype=np.uint64),
        np.zeros(TT_SIZE, dtype=np.int16),
        np.zeros(TT_SIZE, dtype=np.int32),
        np.full(TT_SIZE, -1, dtype=np.int8),
        np.zeros(TT_SIZE, dtype=np.int32),
    )


@njit(cache=False)
def _store_score(score: int, ply: int) -> int:
    if score >= MATE_THRESHOLD:
        return score + ply
    if score <= -MATE_THRESHOLD:
        return score - ply
    return score


@njit(cache=False)
def _retrieve_score(score: int, ply: int) -> int:
    if score >= MATE_THRESHOLD:
        return score - ply
    if score <= -MATE_THRESHOLD:
        return score + ply
    return score


@njit(cache=False)
def tt_probe(tt: tuple[np.ndarray, ...], key: np.uint64) -> int:
    """Index of the entry for `key` if it holds that key, else -1."""
    idx = np.int64(key & np.uint64(TT_MASK))
    if tt[3][idx] >= 0 and tt[0][idx] == key:
        return int(idx)
    return -1


@njit(cache=False)
def tt_store(
    tt: tuple[np.ndarray, ...], key: np.uint64, depth: int, score: int, flag: int, move: int
) -> None:
    idx = np.int64(key & np.uint64(TT_MASK))
    tt[0][idx] = key
    tt[1][idx] = depth
    tt[2][idx] = score
    tt[3][idx] = flag
    tt[4][idx] = move


@njit(cache=False, nogil=True)
def negamax(
    state: np.ndarray,
    undo: np.ndarray,
    acc: np.ndarray,
    acc_stack: np.ndarray,
    depth: int,
    alpha: int,
    beta: int,
    ply: int,
    nodes: np.ndarray,
    abort: np.ndarray,
    tt: tuple[np.ndarray, ...],
    killers: np.ndarray,
    history: np.ndarray,
    weights: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float],
    correction_weight: float,
    extended: bool,
    cap: float,
    extra: np.ndarray,
    qmoves: np.ndarray,
    qkeys: np.ndarray,
    moves_stack: np.ndarray,
    use_lmr: bool,
    use_history: bool,
    use_futility: bool,
) -> int:
    nodes[0] += 1
    if abort[0] != 0:
        return ABORTED
    if int(state[15]) >= 100:
        return 0

    key = core.transposition_key(state, undo)
    tt_move = 0
    idx = tt_probe(tt, key)
    if idx >= 0:
        tt_move = int(tt[4][idx])
        if int(tt[1][idx]) >= depth:
            tt_score = _retrieve_score(int(tt[2][idx]), ply)
            flag = int(tt[3][idx])
            if flag == EXACT:
                return tt_score
            if flag == LOWER and tt_score >= beta:
                return tt_score
            if flag == UPPER and tt_score <= alpha:
                return tt_score

    in_check = core.in_check(state)
    if tt_move == 0 and depth >= 4 and not in_check:
        depth -= 1  # internal iterative reduction: no table move, so a cheaper first pass
    w1t = weights[0]
    static = 0
    have_static = False
    if (
        use_futility
        and 0 < depth <= RFP_MAX_DEPTH
        and not in_check
        and abs(beta) < MATE_THRESHOLD
    ):
        if extended:
            output, material = forward_ext(
                state, acc, extra, w1t, weights[1], weights[2], weights[3], weights[4], cap
            )
        else:
            output, material = forward_from_accumulator(
                state, acc, w1t, weights[1], weights[2], weights[3], weights[4], cap
            )
        white_score = material + correction_weight * (output - material)
        static = int(white_score if int(state[12]) == 0 else -white_score)
        have_static = True
        if static - RFP_MARGIN * depth >= beta:
            return static

    if (
        depth >= NULL_MOVE_MIN_DEPTH
        and not in_check
        and not core.last_was_null(state, undo)
        and core.non_pawn_material(state, int(state[12])) > 0
    ):
        null_reduction = 3 + depth // 4  # deeper base reduction, growing with depth
        core.make_null(state, undo)
        null_score = -negamax(
            state, undo, acc, acc_stack, depth - 1 - null_reduction, -beta, -beta + 1,
            ply + 1, nodes, abort, tt, killers, history, weights, correction_weight,
            extended, cap, extra, qmoves, qkeys, moves_stack, use_lmr, use_history, use_futility,
        )
        core.unmake_null(state, undo)
        if null_score == -ABORTED or null_score == ABORTED:
            return ABORTED
        if null_score >= beta:
            return null_score

    if in_check and ply + 1 < killers.shape[0]:
        depth += 1  # check extension (moved ahead of the staged table move)
    kp = ply if ply < killers.shape[0] else killers.shape[0] - 1
    original_alpha = alpha
    best_score = -INF
    best_move = 0
    tt_searched = False
    stage_tt = depth > 0 and tt_move != 0 and core.is_pseudo_legal(state, tt_move)
    if stage_tt and core.is_legal(state, undo, tt_move):
        # Staged generation: search the table move before generating anything. A
        # cutoff here skips move generation and ordering for the whole node.
        accumulator.push(state, undo, tt_move, acc, acc_stack, w1t)
        score = -negamax(
            state, undo, acc, acc_stack, depth - 1, -beta, -alpha, ply + 1, nodes,
            abort, tt, killers, history, weights, correction_weight, extended, cap,
            extra, qmoves, qkeys, moves_stack, use_lmr, use_history, use_futility,
        )
        accumulator.pop(state, undo, acc, acc_stack, w1t)
        if score == -ABORTED or score == ABORTED:
            return ABORTED
        tt_searched = True
        best_score = score
        best_move = tt_move
        if score > alpha:
            alpha = score
        if alpha >= beta:
            if (core.move_flags(tt_move) & core.FLAG_CAPTURE) == 0:
                if killers[kp, 0] != tt_move:
                    killers[kp, 1] = killers[kp, 0]
                    killers[kp, 0] = tt_move
                if use_history:
                    side = int(state[12])
                    history[side, core.move_from(tt_move), core.move_to(tt_move)] += depth * depth
            tt_store(tt, key, depth, _store_score(best_score, ply), LOWER, best_move)
            return best_score
    row = ply if ply < moves_stack.shape[0] else moves_stack.shape[0] - 1
    moves = moves_stack[row]
    if depth <= 0:
        return quiescence(
            state, undo, acc, acc_stack, alpha, beta, ply, nodes, weights, correction_weight,
            qmoves, qkeys, extended, cap, extra, abort,
        )
    # Lazy legality: pseudo-legal moves, ordered; each is tested as it is pushed.
    n = core.generate_pseudo(state, moves, False)
    mover = int(state[12])
    legal = 1 if tt_searched else 0

    ordered = order_moves_history(
        state, moves, n, tt_move, int(killers[kp, 0]), int(killers[kp, 1]),
        history if use_history else np.zeros((2, 64, 64), dtype=np.int64),
    )
    if not tt_searched and n > 0:
        best_move = int(ordered[0])
    futile = False
    if use_futility and depth <= 2 and not in_check and abs(alpha) < MATE_THRESHOLD:
        margin = FUTILITY_MARGIN_1 if depth == 1 else FUTILITY_MARGIN_2
        if not have_static:
            w2 = weights[1]
            b2 = weights[2]
            w3 = weights[3]
            b3 = weights[4]
            if extended:
                output, material = forward_ext(state, acc, extra, w1t, w2, b2, w3, b3, cap)
            else:
                output, material = forward_from_accumulator(
                    state, acc, w1t, w2, b2, w3, b3, cap
                )
            white_score = material + correction_weight * (output - material)
            static = int(white_score if int(state[12]) == 0 else -white_score)
        futile = static + margin <= alpha
    for index in range(n):
        move = int(ordered[index])
        if tt_searched and move == tt_move:
            continue  # already searched at the staged step
        is_cap = (core.move_flags(move) & core.FLAG_CAPTURE) != 0
        accumulator.push(state, undo, move, acc, acc_stack, w1t)
        if core.is_attacked(state, core.king_square(state, mover), 1 - mover):
            accumulator.pop(state, undo, acc, acc_stack, w1t)
            continue  # illegal: left the king in check
        legal_index = legal  # legal moves before this one, as the old ordering counted
        legal += 1
        gives_check = core.in_check(state)
        quiet = not is_cap and core.move_promo(move) == 0 and not gives_check
        if futile and legal_index > 0 and quiet:
            accumulator.pop(state, undo, acc, acc_stack, w1t)
            continue
        reduce = (
            use_lmr
            and depth >= LMR_MIN_DEPTH
            and legal_index >= LMR_FULL_DEPTH_MOVES
            and not in_check
            and quiet
        )
        if reduce:
            r = LMR_TABLE[min(depth, 63), min(legal_index, 63)]
            if r > depth - 1:
                r = depth - 1
            score = -negamax(
                state, undo, acc, acc_stack, depth - 1 - r, -alpha - 1, -alpha, ply + 1,
                nodes, abort, tt, killers, history, weights, correction_weight, extended,
                cap, extra, qmoves, qkeys, moves_stack, use_lmr, use_history, use_futility,
            )
            if score != -ABORTED and score != ABORTED and score > alpha:
                score = -negamax(
                    state, undo, acc, acc_stack, depth - 1, -beta, -alpha, ply + 1, nodes,
                    abort, tt, killers, history, weights, correction_weight, extended,
                    cap, extra, qmoves, qkeys, moves_stack, use_lmr, use_history, use_futility,
                )
        elif use_lmr and legal_index > 0 and beta - alpha > 1:
            # Principal variation search: every later move is expected to fail low, so
            # try it on a null window first and re-search only when it beats alpha.
            # Shares the LMR flag: both are the selective features the equivalence
            # test switches off (null-window bounds in the table shift a root score).
            score = -negamax(
                state, undo, acc, acc_stack, depth - 1, -alpha - 1, -alpha, ply + 1, nodes,
                abort, tt, killers, history, weights, correction_weight, extended, cap,
                extra, qmoves, qkeys, moves_stack, use_lmr, use_history, use_futility,
            )
            if score != -ABORTED and score != ABORTED and alpha < score < beta:
                score = -negamax(
                    state, undo, acc, acc_stack, depth - 1, -beta, -alpha, ply + 1, nodes,
                    abort, tt, killers, history, weights, correction_weight, extended,
                    cap, extra, qmoves, qkeys, moves_stack, use_lmr, use_history, use_futility,
                )
        else:
            score = -negamax(
                state, undo, acc, acc_stack, depth - 1, -beta, -alpha, ply + 1, nodes,
                abort, tt, killers, history, weights, correction_weight, extended, cap,
                extra, qmoves, qkeys, moves_stack, use_lmr, use_history, use_futility,
            )
        accumulator.pop(state, undo, acc, acc_stack, w1t)
        if score == -ABORTED or score == ABORTED:
            return ABORTED
        if score > best_score:
            best_score = score
            best_move = move
        if best_score > alpha:
            alpha = best_score
        if alpha >= beta:
            if not is_cap:
                if killers[kp, 0] != move:
                    killers[kp, 1] = killers[kp, 0]
                    killers[kp, 0] = move
                if use_history:
                    side = int(state[12])
                    history[side, core.move_from(move), core.move_to(move)] += depth * depth
            break

    if legal == 0:
        return -MATE + ply if in_check else 0
    flag = EXACT
    if best_score <= original_alpha:
        flag = UPPER
    elif best_score >= beta:
        flag = LOWER
    tt_store(tt, key, depth, _store_score(best_score, ply), flag, best_move)
    return best_score
