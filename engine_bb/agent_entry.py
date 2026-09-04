"""get_move for the bitboard-backed engine, with pondering between moves. The
submission's agent.py imports this once the port has passed its gates; until then it
is exercised from a candidate directory beside the live tree."""

from __future__ import annotations

import threading

from bitboard.position import Position, warm_up
from engine_bb.ordering import NO_MOVE
from engine_bb.search import Searcher

warm_up()  # compile every jitted path inside the init budget
_searcher = Searcher()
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
