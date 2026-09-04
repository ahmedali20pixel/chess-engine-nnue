"""The submission entrypoint. The platform imports this file and calls get_move."""

import threading

import chess

from engine.search import Searcher

# Import time runs once per game, inside a 60 second budget, before your clock starts.
# Building the Searcher here compiles the jitted eval/ordering functions (see
# engine/eval.py, engine/features.py) now, not on the first move.
_searcher = Searcher()

# Pondering: the contract keeps our process (and its core) alive while the opponent
# thinks, so between get_move calls a background thread searches the position we expect
# to be asked about next -- our move plus the reply the transposition table predicts.
# Everything it learns lands in the same TT the next real search reads. If the
# prediction is wrong nothing is lost but the idle time; if it's right, the next search
# starts from a table that already holds a deep result for the exact position.
#
# The thread is told to stop, and joined, before the real search starts: the search is
# single-threaded by design (one core, and the TT is a plain dict), so the two never run
# at once. The stop is checked every CHECK_EVERY nodes, the same place as the clock, so
# the join costs at most a few milliseconds off the move budget.
_ponder_thread: threading.Thread | None = None
_ponder_stop = threading.Event()


def _stop_pondering() -> None:
    global _ponder_thread
    if _ponder_thread is None:
        return
    _ponder_stop.set()
    _ponder_thread.join()
    _ponder_thread = None


def _start_pondering(fen: str, our_move: str) -> None:
    global _ponder_thread
    board = chess.Board(fen)
    board.push_uci(our_move)
    reply = _searcher.expected_reply(board)
    if reply is None:
        return
    board.push(reply)
    _ponder_stop.clear()
    _ponder_thread = threading.Thread(
        target=_searcher.ponder, args=(board.fen(), _ponder_stop), daemon=True
    )
    _ponder_thread.start()


def get_move(fen: str, time_left_ms: int) -> str:
    """Return a legal move in UCI notation.

    fen           the position to move in; your colour is the side to move
    time_left_ms  your clock before this move, in milliseconds
    returns       "e2e4", or "e7e8q" for a promotion

    The Searcher instance above lives on the module, so its transposition table
    survives between our moves within a game. See engine/search.py for the search.
    """
    _stop_pondering()
    move = _searcher.choose_move(fen, time_left_ms)
    try:
        _start_pondering(fen, move)
    except Exception as error:  # pondering is a bonus; it must never cost the move
        print(f"ponder not started: {error!r}", flush=True)
    return move
