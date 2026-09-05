"""Daily Five, component one: the solver core.

A persistent full-strength Stockfish (data/stockfish/, never shipped, never imported by
engine/, engine_bb/ or agent.py) wrapped around a python-chess game state. One function
matters: `Solver.solve()` returns the best move, its principal variation and the mate
distance for the tracked position. The tracked position advances by incremental move
updates (`play`), so a query never re-enters a position from scratch; `sync` re-seats it
from a fresh FEN when the caller detects a divergence.

Latency target: under 2 s per query, enforced by a wall-clock limit on the search.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine

ROOT = Path(__file__).resolve().parent.parent.parent
STOCKFISH = ROOT / "data" / "stockfish" / "stockfish" / "stockfish-macos-m1-apple-silicon"
_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
_NAME = {
    chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop",
    chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king",
}


@dataclass
class Answer:
    best: str  # UCI
    best_san: str
    pv: list[str]  # SAN line from the tracked position
    score_cp: int | None  # from the side to move; None when a mate score
    mate_in: int | None  # positive: we mate; negative: we are mated
    alternatives: list[tuple[str, str]]  # (SAN, score text) for the other MultiPV lines
    depth: int
    seconds: float


def describe(board: chess.Board) -> str:
    """Plain-language description used to confirm a board read before a move is
    trusted: side to move, material count, castling and en-passant state, and where
    the kings, queens and rooks stand."""
    parts: list[str] = []
    parts.append(f"{'White' if board.turn else 'Black'} to move.")
    for colour, label in ((chess.WHITE, "White"), (chess.BLACK, "Black")):
        pieces = []
        total = 0
        for piece_type in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN):
            count = len(board.pieces(piece_type, colour))
            total += count * _VALUE[piece_type]
            if count:
                pieces.append(f"{count} {_NAME[piece_type]}{'s' if count > 1 else ''}")
        king = board.king(colour)
        king_text = chess.square_name(king) if king is not None else "missing"
        listed = ", ".join(pieces) or "no other pieces"
        parts.append(f"{label}: king {king_text}, {listed} ({total} points).")
    placements = []
    for piece_type in (chess.QUEEN, chess.ROOK):
        for colour, label in ((chess.WHITE, "White"), (chess.BLACK, "Black")):
            squares = [chess.square_name(s) for s in board.pieces(piece_type, colour)]
            if squares:
                plural = "s" if len(squares) > 1 else ""
                placements.append(f"{label} {_NAME[piece_type]}{plural} on {', '.join(squares)}")
    if placements:
        parts.append("; ".join(placements) + ".")
    castling = []
    for colour, label in ((chess.WHITE, "White"), (chess.BLACK, "Black")):
        rights = []
        if board.has_kingside_castling_rights(colour):
            rights.append("kingside")
        if board.has_queenside_castling_rights(colour):
            rights.append("queenside")
        castling.append(
            f"{label} may castle {' and '.join(rights)}" if rights else f"{label} cannot castle"
        )
    parts.append("; ".join(castling) + ".")
    if board.ep_square is not None:
        parts.append(f"En passant possible on {chess.square_name(board.ep_square)}.")
    if board.is_check():
        parts.append("The side to move is in check.")
    return " ".join(parts)


class Solver:
    def __init__(self, seconds: float = 1.8, multipv: int = 3, hash_mb: int = 512) -> None:
        self.seconds = seconds
        self.multipv = multipv
        self.engine = chess.engine.SimpleEngine.popen_uci(str(STOCKFISH))
        self.engine.configure({"Threads": 2, "Hash": hash_mb})  # MultiPV is passed per query
        self.board = chess.Board()

    # ---------------------------------------------------------------- state
    def sync(self, fen: str) -> str:
        """Re-seat the tracked game on a fresh board read. Returns the description
        the caller must confirm against what it sees before trusting any move."""
        self.board = chess.Board(fen)
        if not self.board.is_valid():
            raise ValueError(f"invalid position: {fen} ({self.board.status()!r})")
        return describe(self.board)

    def play(self, move: str) -> None:
        """Incremental update: one move (UCI or SAN) from the tracked position."""
        try:
            parsed = chess.Move.from_uci(move)
            if parsed not in self.board.legal_moves:
                raise ValueError
        except ValueError:
            parsed = self.board.parse_san(move)
        self.board.push(parsed)

    def matches(self, fen: str) -> bool:
        """Does a fresh board read agree with the tracked game (pieces, side to move,
        castling and en passant)?"""
        seen = chess.Board(fen)
        return (
            seen.board_fen() == self.board.board_fen()
            and seen.turn == self.board.turn
            and seen.castling_rights == self.board.castling_rights
            and seen.ep_square == self.board.ep_square
        )

    def fen(self) -> str:
        return self.board.fen()

    # ---------------------------------------------------------------- solving
    def solve(self) -> Answer:
        started = time.monotonic()
        infos = self.engine.analyse(
            self.board, chess.engine.Limit(time=self.seconds), multipv=self.multipv
        )
        elapsed = time.monotonic() - started
        main = infos[0]
        pv_moves = main.get("pv", [])
        score = main["score"].pov(self.board.turn)
        mate = score.mate()
        board = self.board.copy()
        pv_san = []
        for move in pv_moves[:8]:
            pv_san.append(board.san(move))
            board.push(move)
        alternatives = []
        for info in infos[1:]:
            line = info.get("pv", [])
            if not line:
                continue
            alt = info["score"].pov(self.board.turn)
            text = f"mate in {alt.mate()}" if alt.is_mate() else f"{alt.score():+d} cp"
            alternatives.append((self.board.san(line[0]), text))
        return Answer(
            best=pv_moves[0].uci() if pv_moves else "",
            best_san=self.board.san(pv_moves[0]) if pv_moves else "",
            pv=pv_san,
            score_cp=None if score.is_mate() else score.score(),
            mate_in=mate,
            alternatives=alternatives,
            depth=int(main.get("depth", 0)),
            seconds=elapsed,
        )

    def close(self) -> None:
        self.engine.quit()


if __name__ == "__main__":
    solver = Solver()
    print(solver.sync("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"))
    answer = solver.solve()
    print(answer)
    solver.close()
