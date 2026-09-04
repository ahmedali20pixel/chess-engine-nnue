"""Static exchange evaluation (SEE): the net material result of a capture if both sides
keep recapturing on the destination square with their least valuable attacker, for as
long as continuing is profitable. Used only to rank captures for move ordering -- a
wrong SEE value can only make ordering worse, never make the search consider a move it
shouldn't have or skip one it should, since alpha-beta still explores every move
regardless of order. That containment is deliberate: an order-only role is a much safer
place for a new, intricate piece of logic than anything that could prune a move outright.

Known, deliberate simplification: this ignores pins (a piece "attacking" the square
might actually be unable to move there without exposing its own king). Standard
simplification in engines that use SEE purely for ordering, since the cost of being
wrong here is a slightly worse move order, not a wrong search result.
"""

import chess

from engine.constants import PIECE_VALUE

_KING_VALUE = 20_000  # SEE needs a real number for the king; PIECE_VALUE has it at 0


def _value(piece_type: int) -> int:
    return _KING_VALUE if piece_type == chess.KING else int(PIECE_VALUE[piece_type])


def see(board: chess.Board, move: chess.Move) -> int:
    """Positive: the side making `move` comes out ahead in the resulting exchange."""
    to_square = move.to_square
    moving_piece = board.piece_at(move.from_square)
    if moving_piece is None:
        return 0

    if board.is_en_passant(move):
        gains = [_value(chess.PAWN)]
    else:
        victim = board.piece_at(to_square)
        gains = [_value(victim.piece_type) if victim is not None else 0]

    scratch = board.copy(stack=False)
    scratch.push(move)
    attacker_value = _value(moving_piece.piece_type)

    while True:
        attackers = scratch.attackers(scratch.turn, to_square)
        if not attackers:
            break
        least_square = min(attackers, key=lambda sq: _value(_piece_type_at(scratch, sq)))
        least_piece_type = _piece_type_at(scratch, least_square)
        gains.append(attacker_value)
        attacker_value = _value(least_piece_type)
        promotion = (
            chess.QUEEN
            if least_piece_type == chess.PAWN and chess.square_rank(to_square) in (0, 7)
            else None
        )
        scratch.push(chess.Move(least_square, to_square, promotion=promotion))

    # Backward pass: the side that would capture at step i+1 only does so if it's not a
    # net loss for them, so their effective cost to us is max(0, value) not value itself.
    value = gains[-1]
    for i in range(len(gains) - 2, -1, -1):
        value = gains[i] - max(0, value)
    return value


def _piece_type_at(board: chess.Board, square: int) -> int:
    piece_type = board.piece_type_at(square)
    assert piece_type is not None
    return piece_type
