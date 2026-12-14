from tools.match import GameResult, elo_stats


def _results(w, d, l):
    out = [GameResult(0, True, "1-0", "", 0)] * w
    out += [GameResult(0, True, "1/2-1/2", "", 0)] * d
    out += [GameResult(0, True, "0-1", "", 0)] * l
    return out


def test_even_score_is_zero_elo():
    st = elo_stats(_results(10, 10, 10))
    assert abs(st["elo"]) < 1e-9
    assert st["los"] == 0.5


def test_75_percent_is_about_191_elo():
    st = elo_stats(_results(50, 50, 0))
    assert round(st["elo"]) == 191
    assert st["los"] > 0.99


def test_colour_is_accounted_for():
    # A wins as Black
    assert GameResult(0, False, "0-1", "", 0).a_score == 1.0
    assert GameResult(0, False, "1-0", "", 0).a_score == 0.0
