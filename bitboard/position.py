"""Python-side wrapper around bitboard/core.py: FEN in and out, move strings, and a
python-chess-shaped interface (turn, legal_moves, push/pop, is_check, is_capture, ...)
for the search core to call. Per-node work stays inside the compiled functions; this
layer exists so a search written against python-chess can move over method by method.
"""

from __future__ import annotations

import numpy as np

from bitboard import core
from engine_bb import accumulator, network

PIECE_CHARS = "PNBRQKpnbrqk"
PROMO_CHARS = {1: "n", 2: "b", 3: "r", 4: "q"}
PROMO_CODES = {"n": 1, "b": 2, "r": 3, "q": 4}
FILES = "abcdefgh"


def square_name(sq: int) -> str:
    return FILES[sq % 8] + str(sq // 8 + 1)


def parse_square(name: str) -> int:
    return (int(name[1]) - 1) * 8 + FILES.index(name[0])


def move_uci(m: int) -> str:
    text = square_name(core.move_from(m)) + square_name(core.move_to(m))
    promo = core.move_promo(m)
    return text + PROMO_CHARS[promo] if promo else text


class Position:
    """A mutable position with an undo stack. `state` is the raw uint64 array."""

    __slots__ = ("_moves", "acc", "acc_stack", "qkeys", "qmoves", "state", "undo")

    def __init__(self, fen: str | None = None) -> None:
        self.state = np.zeros(core.STATE_SIZE, dtype=np.uint64)
        self.undo = np.zeros((core.MAX_UNDO, core.UNDO_WIDTH), dtype=np.uint64)
        self._moves = np.empty(core.MAX_MOVES, dtype=np.int64)
        # First-layer accumulator of the eval network, kept current by push/pop.
        hidden = int(network.W1T.shape[1]) * (2 if network.PERSPECTIVE else 1)
        self.acc = np.zeros(hidden, dtype=np.float32)
        # Per-ply copies, written only by a king-bucketed net's king moves.
        self.acc_stack = np.zeros((core.MAX_UNDO, hidden), dtype=np.float32)
        # Per-ply move/key buffers for the compiled quiescence search (no per-node allocation).
        self.qmoves = np.zeros((128, core.MAX_MOVES), dtype=np.int64)
        self.qkeys = np.zeros((128, core.MAX_MOVES), dtype=np.int64)
        self.set_fen(fen or "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")

    # ------------------------------------------------------------------ FEN

    def set_fen(self, fen: str) -> None:
        s = self.state
        s[:] = 0
        parts = fen.split()
        placement, turn = parts[0], parts[1]
        castling = parts[2] if len(parts) > 2 else "-"
        ep = parts[3] if len(parts) > 3 else "-"
        halfmove = int(parts[4]) if len(parts) > 4 else 0
        fullmove = int(parts[5]) if len(parts) > 5 else 1
        rank, file = 7, 0
        for ch in placement:
            if ch == "/":
                rank -= 1
                file = 0
            elif ch.isdigit():
                file += int(ch)
            else:
                piece = PIECE_CHARS.index(ch)
                s[piece] |= np.uint64(1) << np.uint64(rank * 8 + file)
                file += 1
        s[12] = 0 if turn == "w" else 1
        rights = 0
        if "K" in castling:
            rights |= 1
        if "Q" in castling:
            rights |= 2
        if "k" in castling:
            rights |= 4
        if "q" in castling:
            rights |= 8
        s[13] = rights
        s[14] = core.NO_SQUARE if ep == "-" else parse_square(ep)
        s[15] = halfmove
        s[16] = fullmove
        s[18] = 0
        s[17] = core.compute_key(s)
        accumulator.refresh(s, network.W1T, network.B1, self.acc)

    def fen(self) -> str:
        s = self.state
        rows = []
        for rank in range(7, -1, -1):
            row = ""
            empty = 0
            for file in range(8):
                p = core.piece_on(s, rank * 8 + file)
                if p == core.NO_PIECE:
                    empty += 1
                else:
                    if empty:
                        row += str(empty)
                        empty = 0
                    row += PIECE_CHARS[p]
            if empty:
                row += str(empty)
            rows.append(row)
        rights = int(s[13])
        castling = "".join(
            ch for ch, bitmask in (("K", 1), ("Q", 2), ("k", 4), ("q", 8)) if rights & bitmask
        )
        # python-chess writes the en-passant square only when an en-passant capture is
        # actually legal; match that so FENs round-trip through both boards identically.
        ep = int(s[14])
        ep_text = (
            square_name(ep)
            if ep != core.NO_SQUARE and core.has_legal_ep(s, self.undo)
            else "-"
        )
        return " ".join(
            [
                "/".join(rows),
                "w" if int(s[12]) == 0 else "b",
                castling or "-",
                ep_text,
                str(int(s[15])),
                str(int(s[16])),
            ]
        )

    # ------------------------------------------------------------- interface

    @property
    def turn(self) -> int:
        return int(self.state[12])

    @property
    def halfmove_clock(self) -> int:
        return int(self.state[15])

    @property
    def fullmove_number(self) -> int:
        return int(self.state[16])

    def legal_moves(self) -> list[int]:
        n = core.generate_legal(self.state, self.undo, self._moves, False)
        moves: list[int] = self._moves[:n].tolist()  # one C call, not a comprehension
        return moves

    def legal_moves_array(self) -> tuple[np.ndarray, int]:
        """(copy of the legal moves as an int64 array, count) -- for the search loop,
        which orders and iterates them without building a Python list."""
        n = core.generate_legal(self.state, self.undo, self._moves, False)
        return self._moves[:n].copy(), n

    def legal_captures_array(self) -> tuple[np.ndarray, int]:
        n = core.generate_legal(self.state, self.undo, self._moves, True)
        return self._moves[:n].copy(), n

    def legal_captures(self) -> list[int]:
        n = core.generate_legal(self.state, self.undo, self._moves, True)
        moves: list[int] = self._moves[:n].tolist()
        return moves

    def push(self, m: int) -> None:
        accumulator.push(self.state, self.undo, m, self.acc, self.acc_stack, network.W1T)

    def pop(self) -> None:
        accumulator.pop(self.state, self.undo, self.acc, self.acc_stack, network.W1T)

    def is_check(self) -> bool:
        return bool(core.in_check(self.state))

    def gives_check(self, m: int) -> bool:
        return bool(core.gives_check(self.state, self.undo, m))

    def is_capture(self, m: int) -> bool:
        return bool(int(core.move_flags(m)) & core.FLAG_CAPTURE)

    def is_en_passant(self, m: int) -> bool:
        return bool(int(core.move_flags(m)) & core.FLAG_EP)

    def is_zeroing(self, m: int) -> bool:
        if core.move_flags(m) & core.FLAG_CAPTURE:
            return True
        piece = core.piece_on(self.state, core.move_from(m))
        return piece % 6 == core.PAWN

    def piece_type_at(self, sq: int) -> int | None:
        p = core.piece_on(self.state, sq)
        return None if p == core.NO_PIECE else p % 6 + 1  # python-chess numbering

    def transposition_key(self) -> int:
        return int(core.transposition_key(self.state, self.undo))

    def pieces_mask(self, piece_type: int, color: int) -> int:
        """piece_type in python-chess numbering (PAWN=1 .. KING=6)."""
        return int(self.state[6 * color + piece_type - 1])

    def parse_uci(self, uci: str) -> int:
        frm, to = parse_square(uci[:2]), parse_square(uci[2:4])
        promo = PROMO_CODES[uci[4]] if len(uci) > 4 else 0
        for m in self.legal_moves():
            if core.move_from(m) == frm and core.move_to(m) == to and core.move_promo(m) == promo:
                return m
        raise ValueError(f"illegal uci {uci!r} in {self.fen()}")

    def perft(self, depth: int) -> int:
        return int(core.perft(self.state, self.undo, depth))


def warm_up() -> None:
    """Compile every jitted path once (at import in the agent, inside the init budget)."""
    p = Position("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
    p.perft(2)
    for m in p.legal_moves():
        p.gives_check(m)
        break
    p.legal_captures()
    p.transposition_key()
    q = Position("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3")
    q.transposition_key()
