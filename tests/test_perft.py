"""Perft: count every legal move sequence to a fixed depth and compare with
known-correct totals. Any bug in move generation (castling, en passant,
promotion, pins, checks) shows up as a wrong count."""
import pytest

from engine.board import START_FEN, Board, perft

KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
POS3 = "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"
POS4 = "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1"
POS5 = "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8"
POS6 = "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10"

CASES = [
    (START_FEN, 1, 20),
    (START_FEN, 2, 400),
    (START_FEN, 3, 8902),
    (KIWIPETE, 1, 48),
    (KIWIPETE, 2, 2039),
    (KIWIPETE, 3, 97862),
    (POS3, 1, 14),
    (POS3, 2, 191),
    (POS3, 3, 2812),
    (POS3, 4, 43238),
    (POS4, 1, 6),
    (POS4, 2, 264),
    (POS4, 3, 9467),
    (POS5, 1, 44),
    (POS5, 2, 1486),
    (POS5, 3, 62379),
    (POS6, 1, 46),
    (POS6, 2, 2079),
]


@pytest.mark.parametrize("fen,depth,expected", CASES)
def test_perft(fen, depth, expected):
    board = Board(fen)
    assert perft(board, depth) == expected
    # make/unmake must restore the position exactly
    assert board.fen() == Board(fen).fen()
    assert board.hash == Board(fen).hash


@pytest.mark.slow
def test_perft_start_depth4():
    assert perft(Board(), 4) == 197281
