from engine.board import Board
from engine.search import Searcher


def best(fen, depth=4, movetime=None):
    return Searcher().search(Board(fen), max_depth=depth, movetime=movetime)


def test_mate_in_one():
    # Back-rank mate: Re8#
    r = best("6k1/5ppp/8/8/8/8/8/4R1K1 w - - 0 1", depth=3)
    assert r.move.uci() == "e1e8"
    assert r.mate_in == 1


def test_mate_in_two():
    # Nf6+ gxf6 Bxf7#
    r = best("r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1", depth=5)
    assert r.move.uci() == "d5f6"
    assert r.mate_in == 2


def test_wins_hanging_queen():
    r = best("4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1", depth=3)
    assert r.move.uci() == "d2d5"


def test_avoids_stalemate_when_winning():
    # K+Q vs K: engine must never pick a stalemating move.
    b = Board("7k/8/5K2/8/8/8/8/6Q1 w - - 0 1")
    r = Searcher().search(b, max_depth=4)
    b.push(r.move)
    assert b.outcome() != ("1/2-1/2", "stalemate")


def test_finds_scholars_mate():
    # White: Qxf7# is mate in one here (Scholar's mate pattern).
    r = best("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", depth=3)
    assert r.move.uci() == "h5f7"


def test_respects_movetime():
    import time
    t = time.perf_counter()
    r = best("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", depth=64, movetime=0.5)
    assert r.move is not None
    assert time.perf_counter() - t < 1.5


def test_no_moves_returns_none():
    # Fool's mate: white is checkmated, so there is no move to return.
    r = best("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    assert r.move is None
