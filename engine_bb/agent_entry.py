"""get_move for the bitboard-backed engine, with pondering between moves. The
submission's agent.py imports this once the port has passed its gates; until then it
is exercised from a candidate directory beside the live tree."""

from __future__ import annotations

import threading

from engine_bb import network, nn_eval_ext

if nn_eval_ext.available():
    network.select("ext")

from bitboard.position import Position, warm_up
from engine_bb.ordering import NO_MOVE
from engine_bb.search import Searcher

warm_up()  # compile the board's jitted paths inside the init budget
print(f"eval: {network.describe()}", flush=True)


def _compile_search_paths() -> None:
    """Run one short real search at import so every compiled path the search uses --
    ordering, SEE, the accumulator, the quiescence search, the network forward -- is
    compiled here, inside the 60s init budget, and never on the clock. Without this the
    first get_move paid ~3s of JIT before its first node, which at a low clock is a
    flag. A throwaway Searcher so the real one starts with an empty table."""
    throwaway = Searcher()
    middlegame = "r1bq1rk1/pp2ppbp/2np1np1/2p5/2P4P/2NP1NP1/PP2PPB1/R1BQK2R w KQ - 0 8"
    throwaway.choose_move(middlegame, 6000)
    throwaway.choose_move("8/8/8/3k4/8/8/4Q3/4K3 w - - 0 1", 1000)  # tablebase bridge path


_compile_search_paths()
_searcher = Searcher()
_ponder_thread: threading.Thread | None = None
_ponder_stop = threading.Event()


def _stop_pondering() -> None:
    global _ponder_thread
    if _ponder_thread is None:
        return
    _ponder_stop.set()
    _searcher.request_stop()
    _ponder_thread.join()
    _ponder_thread = None


def _start_pondering(fen: str, our_move: str) -> None:
    global _ponder_thread
    position = Position(fen)
    position.push(position.parse_uci(our_move))
    reply = _searcher.expected_reply(position)
    if reply == NO_MOVE:
        return
    position.push(reply)
    _ponder_stop.clear()
    _ponder_thread = threading.Thread(
        target=_searcher.ponder, args=(position.fen(), _ponder_stop), daemon=True
    )
    _ponder_thread.start()


def get_move(fen: str, time_left_ms: int) -> str:
    _stop_pondering()
    move = _searcher.choose_move(fen, time_left_ms)
    try:
        _start_pondering(fen, move)
    except Exception as error:  # pondering is a bonus; it must never cost the move
        print(f"ponder not started: {error!r}", flush=True)
    return move
