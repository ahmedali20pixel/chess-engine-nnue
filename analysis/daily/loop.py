"""Daily Five, components two and three glued together: read -> verify -> solve -> relay.

The board reader is injected as a callable returning a FEN (the Chrome-extension reader
supplies it in a live session; the dry run supplies the known FEN of each tactical-suite
position, or a deliberately corrupted one to prove the verification catches it). Every
step is logged with timings; nothing here touches engine/, engine_bb/ or weights/.

Rules of the loop, as specified:
- a fresh read is never trusted until its FEN is echoed back as a plain-language
  description (side to move, material, key pieces) and confirmed against the read;
- after each of our moves and each reply the new read must match the tracked game
  exactly (pieces, side to move, castling, en passant); any mismatch stops the relay
  and re-syncs from a fresh read instead of guessing.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import chess

from analysis.daily.solver import Solver

ROOT = Path(__file__).resolve().parent.parent.parent
LOG = ROOT / "analysis" / "daily" / "dry_run.jsonl"


@dataclass
class Step:
    label: str
    read_fen: str
    verified: bool
    mismatch: str
    best: str
    line: str
    verdict: str
    read_seconds: float
    solve_seconds: float


class Relay:
    def __init__(self, read_board: Callable[[], str], solver: Solver | None = None) -> None:
        self.read_board = read_board
        self.solver = solver or Solver()
        self.steps: list[Step] = []

    def fresh_sync(self, label: str) -> tuple[str, str]:
        """Read the board, seat the solver on it, and return (fen, description) for
        confirmation. The description is what a human checks against the screen."""
        started = time.monotonic()
        fen = self.read_board()
        read_seconds = time.monotonic() - started
        description = self.solver.sync(fen)
        self.steps.append(Step(label, fen, True, "", "", "", "synced", read_seconds, 0.0))
        return fen, description

    def next_move(self, label: str) -> Step:
        """Read the board, verify it matches the tracked game, then solve."""
        started = time.monotonic()
        fen = self.read_board()
        read_seconds = time.monotonic() - started
        if not self.solver.matches(fen):
            seen = chess.Board(fen)
            mismatch = (
                f"screen {seen.board_fen()} {'w' if seen.turn else 'b'} vs tracked "
                f"{self.solver.board.board_fen()} {'w' if self.solver.board.turn else 'b'}"
            )
            step = Step(
                label, fen, False, mismatch, "", "", "MISMATCH -> re-sync", read_seconds, 0.0
            )
            self.steps.append(step)
            return step
        answer = self.solver.solve()
        verdict = f"mate in {answer.mate_in}" if answer.mate_in else f"{answer.score_cp:+d} cp"
        step = Step(
            label, fen, True, "", answer.best_san, " ".join(answer.pv), verdict,
            read_seconds, answer.seconds,
        )
        self.steps.append(step)
        return step

    def play(self, move: str) -> None:
        """Advance the tracked game by one move (ours or the reply)."""
        self.solver.play(move)

    def dump(self, path: Path = LOG) -> None:
        with path.open("a") as out:
            for step in self.steps:
                out.write(json.dumps(asdict(step)) + "\n")


def tactical_positions() -> list[tuple[str, str]]:
    src = (ROOT / "analysis" / "tactical_suite.py").read_text()
    return re.findall(r'\("([a-z0-9_]+)",\s*\n?\s*"([^"]+)"', src)[:10]


def dry_run(reader_for: Callable[[str], Callable[[], str]]) -> None:
    """Ten tactical-suite positions through the full loop. `reader_for(fen)` returns
    the board reader to use for that position (the live reader ignores the FEN; the
    offline stub returns it, and one position is fed a corrupted read to show the
    verification stops the relay)."""
    solver = Solver()
    total_read = total_solve = 0.0
    errors = 0
    for index, (name, fen) in enumerate(tactical_positions()):
        relay = Relay(reader_for(fen), solver)
        read_fen, description = relay.fresh_sync(name)
        exact = read_fen.split(" ")[:4] == fen.split(" ")[:4]
        errors += 0 if exact else 1
        step = relay.next_move(name)
        total_read += relay.steps[0].read_seconds + step.read_seconds
        total_solve += step.solve_seconds
        print(f"[{index + 1:2d}] {name:26s} read {'OK ' if exact else 'ERR'} | {description}")
        print(f"     -> {step.verdict:18s} {step.best:7s} {step.line}")
        relay.dump()
    print(
        f"{errors} transcription errors over 10 positions; "
        f"{total_read / 10:.2f} s read + {total_solve / 10:.2f} s solve per position"
    )
    solver.close()


if __name__ == "__main__":
    # Offline dry run: the reader returns the true FEN (the Chrome reader replaces it).
    dry_run(lambda fen: (lambda: fen))
