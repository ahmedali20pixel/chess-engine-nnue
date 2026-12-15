"""Syzygy endgame tablebase lookup. Where the position holds few enough pieces to be
covered, the correct move is retrieved directly rather than searched for, which yields a
provably correct result. The complete five-piece set occupies some 940 MiB and so far
exceeds the 50 MB submission limit; this ships the complete three- and four-piece set,
about 4.1 MiB, together with rook and pawn against rook, a further 32.7 MiB, giving
approximately 36.8 MiB in total. Rook and pawn against rook is the most common endgame
structure in practical play, and a shallow search guided by an imprecise evaluation is
liable to misplay it in either direction, surrendering a theoretical win or conceding a
theoretical draw. The files reside in syzygy/ at the repository root and are included in
the archive by the Makefile's `--include syzygy`.

A five-piece position of any other material combination fails cleanly. python-chess
raises KeyError where a table is absent, upon which probe_move returns None for the
position as a whole, so that it falls through to the normal search in the same manner as
a position of six pieces or more. An earlier implementation skipped only the failing move
and selected among the remainder; in a king and two pawns against rook ending this chose
the single move whose capture reply reduced to a table that was present, thereby
surrendering the rook (round 40)."""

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
    """The provably correct move from the tablebase, or None where the position is not
    covered, whether through holding too many pieces or through lacking a table for its
    exact material split, and None also where the tablebase failed to load. Callers fall
    back to the normal search upon None.

    The move selected is the one maximising WDL for the side to move (win > cursed win >
    draw > blessed loss > loss). Among moves of equal WDL a zeroing move, meaning a pawn
    move or a capture, is preferred, and only thereafter the smallest DTZ. That preference
    is material to correctness. Syzygy DTZ measures the distance to the *next zeroing
    move*, so in a pawn ending every move preserving the win, a king shuffle as readily as
    the pawn advance that actually wins, may carry an identical DTZ; a tie broken by
    generation order, which places king moves first, selected the shuffle on every
    occasion, until threefold repetition drew a won king and two pawns against king in a
    rated game. A zeroing move can never repeat a position and resets the fifty-move
    counter, so preferring one wherever it preserves the WDL constitutes progress by
    definition. In pawnless endings no zeroing move is available to prefer and DTZ is
    informative, so behaviour there is unchanged. Among moves of equal WDL that are not
    zeroing, one leaving the opponent a capture ranks below one that does not, since DTZ
    considered alone rewards sacrifices (see the comment within the loop). A move repeating
    a position already seen in the game ranks below any move of the same WDL that does not,
    and where every winning move repeats, None is returned so that the search, which
    locates mates in such endings, assumes control instead of shuffling into a threefold
    repetition.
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
