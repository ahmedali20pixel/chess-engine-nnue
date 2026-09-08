"""Syzygy endgame tablebase lookup. When the current position has few enough pieces to
be covered, the correct move is looked up directly instead of searched or evaluated --
provably correct, not a heuristic. The full 5-piece set runs ~940 MiB, far past the 50 MB
cap, so this ships the complete 3-4-piece set (~4.1 MiB) plus KRPvKR specifically
(~32.7 MiB more, ~36.8 MiB total) -- rook-and-pawn vs rook is the single most common
endgame structure in practical chess and one shallow search + a noisy eval are prone to
misplaying (drawing a technically winning position, or losing a technically drawn one).
Files live in syzygy/ at the repo root (shipped in the zip, see the Makefile's
`--include syzygy`) and are otherwise unrelated to anything else here.

Probing a 5-piece position outside KRPvKR (some other material combination) fails
cleanly: python-chess raises KeyError for a missing table, and probe_move below then
returns None for the whole position, so an uncovered 5-piece position falls through to
the normal search exactly like any 6+-piece position does. (It used to skip only the
failing move and choose among the rest, which in KPPvKR picked the one move whose
capture reply reduced to a shipped table -- the move that hung the rook. Round 40.)
"""

from pathlib import Path

import chess
import chess.syzygy

_SYZYGY_DIR = Path(__file__).resolve().parent.parent / "syzygy"
_MAX_PIECES = 5  # the full 3-4-piece set, plus KRPvKR specifically -- see module docstring

try:
    _tablebase: chess.syzygy.Tablebase | None = chess.syzygy.open_tablebase(str(_SYZYGY_DIR))
except Exception:
    _tablebase = None

# Positions that have occurred in this game (either side to move). DTZ is the distance
# to the next zeroing move, and in a pawnless win the fastest zeroing move is often a
# piece sacrifice the "safe" rule below rightly refuses -- after which the remaining
# moves all carry the same DTZ and nothing measures progress. Round 69 (Sep 8 2026):
# K+Q+B vs K, Qc5+/Qd6 repeated from move 80 until the threefold. The process lives
# for one game, so a module-level set is the game history.
_seen_keys: set[object] = set()


def remember(board: chess.Board) -> None:
    """Record that this position has occurred in the game."""
    _seen_keys.add(board._transposition_key())


def probe_move(board: chess.Board) -> chess.Move | None:
    """The provably correct move from the tablebase, or None if this position isn't
    covered (too many pieces, or no table for this exact material split) or the
    tablebase failed to load. Callers fall back to the normal search on None.

    Picks the move that maximises WDL for us first (win > cursed win > draw > blessed
    loss > loss). Among WDL ties, prefers a zeroing move (a pawn move or a capture) and
    only then the smallest DTZ. The zeroing preference is not cosmetic: Syzygy DTZ is
    the distance to the *next zeroing move*, so in a pawn ending every move that keeps
    the win -- a king shuffle as much as the pawn push that actually wins -- can carry
    the identical DTZ, and a tie broken by generation order (king moves first) chose
    the shuffle every time, until threefold repetition turned K+2P vs K into a draw in
    a real game. A zeroing move can never repeat a position and resets the 50-move
    counter, so preferring one whenever it keeps the WDL is exactly "make progress".
    In pawnless endings there is no zeroing move to prefer and DTZ is informative, so
    behaviour there is unchanged. Among WDL-equal, non-zeroing moves, a move that
    leaves the opponent a capture is ranked below one that does not (see the comment in
    the loop): DTZ alone rewards sacrifices. A move that repeats a position already
    seen in this game ranks below any move of the same WDL that does not, and when
    every winning move repeats, None is returned so the search (which finds mates in
    these endings) takes over rather than shuffle into a threefold.
    """
    if _tablebase is None or chess.popcount(board.occupied) > _MAX_PIECES:
        return None

    try:
        best_move: chess.Move | None = None
        best_key: tuple[int, int, int, int, int] | None = None
        for move in board.legal_moves:
            zeroing = int(board.is_zeroing(move))
            board.push(move)
            try:
                if board.is_checkmate():
                    return move
                fresh = int(board._transposition_key() not in _seen_keys)
                wdl_for_us = -_tablebase.probe_wdl(board)
                dtz_for_us = -_tablebase.probe_dtz(board)
                # A move that lets the opponent capture makes DTZ look tiny, because
                # the opponent's capture *is* the next zeroing move -- so min-DTZ on its
                # own happily sacrifices a rook in KRRvK ("Re5 Kxe5", still a win, but
                # a slower one and a real loss in anything less lopsided). Among moves
                # that keep the same WDL, prefer the ones that hand the opponent no
                # capture at all; only then let DTZ pick the fastest.
                safe = int(not any(board.generate_legal_captures()))
            except KeyError:
                # Uncovered material for this move. Do NOT skip it and pick among the
                # rest: in a live game (round 40, KPPvKR, a table we do not ship) every
                # move failed except the one that hung the rook -- the capture reduced
                # to a table we do have, so it was the only "probeable" move and got
                # chosen. A position with any uncovered move is an uncovered position:
                # fall back to the search.
                return None
            finally:
                board.pop()
            key = (wdl_for_us, fresh, zeroing, safe, -dtz_for_us)
            if best_key is None or key > best_key:
                best_key, best_move = key, move
        if best_key is not None and best_key[0] > 0 and best_key[1] == 0:
            return None  # every winning move repeats a position: let the search mate
        return best_move
    except Exception:
        # Never let a tablebase quirk crash the agent -- worst case, fall back to search.
        return None
