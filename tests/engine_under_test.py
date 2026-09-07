"""Which engine the behavioural tests exercise. Default: the python-chess-backed
engine/ package. With AICHESS_ENGINE=bb the same tests run against the bitboard port
(engine_bb/), which is how a bitboard candidate is judged by the live-loss corpus and
the regression positions before it is allowed into the submission."""

from __future__ import annotations

import os
import unittest
from collections.abc import Callable
from types import ModuleType
from typing import Any

if os.environ.get("AICHESS_ENGINE") == "bb":
    # The agent entry selects the shipped network (weights/eval_lab_weights.npz with
    # its correction weight) at import. Without it the tests would search with the
    # base network the lab nets replaced -- which is what happened from V9.2 to V9.13
    # (found Sep 7 2026): every corpus replay judged the wrong eval.
    import engine_bb.agent_entry  # noqa: F401
    import engine_bb.search as search_module
    from engine_bb.search import Searcher

    # Compile every jitted search path now, as the agent does at import, so the first
    # timed test does not spend its budget on JIT.
    Searcher().choose_move(
        "r1bq1rk1/pp2ppbp/2np1np1/2p5/2P4P/2NP1NP1/PP2PPB1/R1BQK2R w KQ - 0 8", 6000
    )
else:
    import engine.search as search_module  # type: ignore[no-redef]
    from engine.search import Searcher  # type: ignore[assignment]

ENGINE_NAME = "bitboard" if os.environ.get("AICHESS_ENGINE") == "bb" else "python-chess"


def get_search_module() -> ModuleType:
    return search_module


def scale_budget(factor: float) -> Callable[[], None]:
    """Scale the per-move budget the search actually uses (the search binds the
    budget function name at import, so the patch lands on the search module). Returns
    a function that restores the original."""
    original: Callable[..., float] = getattr(search_module, "budget_seconds")  # noqa: B009

    def scaled(*args: Any) -> float:
        return original(*args) * factor

    setattr(search_module, "budget_seconds", scaled)  # noqa: B010

    def restore() -> None:
        setattr(search_module, "budget_seconds", original)  # noqa: B010

    return restore


def open_on_python_chess[F: Callable[..., Any]](test: F) -> F:
    """Mark a test as an expected failure for the python-chess engine only: a live
    mistake it still repeats at platform budget, which the bitboard port (reaching
    depth 5+) is required to avoid."""
    if ENGINE_NAME == "python-chess":
        return unittest.expectedFailure(test)
    return test


__all__ = ["ENGINE_NAME", "Searcher", "get_search_module", "open_on_python_chess", "scale_budget"]
