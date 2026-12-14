import random

from engine.board import Board
from engine.evaluate import MAX_PHASE, evaluate, features
from engine.params import PARAMS
from tools.openings import load_openings


def eval_from_features(board):
    counts, phase = features(board)
    mg = sum(PARAMS[k][0] * n for k, n in counts.items())
    eg = sum(PARAMS[k][1] * n for k, n in counts.items())
    score = (mg * phase + eg * (MAX_PHASE - phase)) // MAX_PHASE
    return score if board.white else -score


def _positions(n=300):
    rng = random.Random(5)
    openings = load_openings()
    out = []
    while len(out) < n:
        b = Board(rng.choice(openings))
        for _ in range(rng.randint(0, 60)):
            moves = b.legal_moves()
            if not moves:
                break
            b.push(rng.choice(moves))
        out.append(Board(b.fen()))
    return out


def test_features_match_evaluate():
    for b in _positions():
        assert evaluate(b) == eval_from_features(b), b.fen()


def test_start_position_is_symmetric():
    # Only the tempo bonus separates the sides.
    b = Board()
    counts, _ = features(b)
    assert counts == {"tempo": 1}


def test_mirrored_position_scores_the_same():
    fen = "r1bqk2r/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQK2R w KQkq - 0 7"
    mirrored = "r1bqk2r/pp1n1ppp/2pbpn2/3p4/2PP4/2N1PN2/PP2BPPP/R1BQK2R b KQkq - 0 7"
    assert evaluate(Board(fen)) == evaluate(Board(mirrored))


def test_passed_pawn_is_worth_more_further_up():
    near = Board("4k3/8/8/8/8/8/P7/4K3 w - - 0 1")
    far = Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    assert evaluate(far) > evaluate(near)
