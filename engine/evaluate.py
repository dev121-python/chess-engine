"""Static evaluation: material plus piece-square tables, tapered between
middlegame and endgame for the king. Based on Tomasz Michniewski's
"Simplified Evaluation Function". Scores are in centipawns.
"""
from .board import SQUARES, file_of, rank_of

PIECE_VALUE = {"P": 100, "N": 320, "B": 330, "R": 500, "Q": 900, "K": 0}

# Tables are written from White's point of view with rank 8 on the first row,
# so they read like a board diagram.
_PST = {
    "P": [
          0,   0,   0,   0,   0,   0,   0,   0,
         50,  50,  50,  50,  50,  50,  50,  50,
         10,  10,  20,  30,  30,  20,  10,  10,
          5,   5,  10,  25,  25,  10,   5,   5,
          0,   0,   0,  20,  20,   0,   0,   0,
          5,  -5, -10,   0,   0, -10,  -5,   5,
          5,  10,  10, -20, -20,  10,  10,   5,
          0,   0,   0,   0,   0,   0,   0,   0,
    ],
    "N": [
        -50, -40, -30, -30, -30, -30, -40, -50,
        -40, -20,   0,   0,   0,   0, -20, -40,
        -30,   0,  10,  15,  15,  10,   0, -30,
        -30,   5,  15,  20,  20,  15,   5, -30,
        -30,   0,  15,  20,  20,  15,   0, -30,
        -30,   5,  10,  15,  15,  10,   5, -30,
        -40, -20,   0,   5,   5,   0, -20, -40,
        -50, -40, -30, -30, -30, -30, -40, -50,
    ],
    "B": [
        -20, -10, -10, -10, -10, -10, -10, -20,
        -10,   0,   0,   0,   0,   0,   0, -10,
        -10,   0,   5,  10,  10,   5,   0, -10,
        -10,   5,   5,  10,  10,   5,   5, -10,
        -10,   0,  10,  10,  10,  10,   0, -10,
        -10,  10,  10,  10,  10,  10,  10, -10,
        -10,   5,   0,   0,   0,   0,   5, -10,
        -20, -10, -10, -10, -10, -10, -10, -20,
    ],
    "R": [
          0,   0,   0,   0,   0,   0,   0,   0,
          5,  10,  10,  10,  10,  10,  10,   5,
         -5,   0,   0,   0,   0,   0,   0,  -5,
         -5,   0,   0,   0,   0,   0,   0,  -5,
         -5,   0,   0,   0,   0,   0,   0,  -5,
         -5,   0,   0,   0,   0,   0,   0,  -5,
         -5,   0,   0,   0,   0,   0,   0,  -5,
          0,   0,   0,   5,   5,   0,   0,   0,
    ],
    "Q": [
        -20, -10, -10,  -5,  -5, -10, -10, -20,
        -10,   0,   0,   0,   0,   0,   0, -10,
        -10,   0,   5,   5,   5,   5,   0, -10,
         -5,   0,   5,   5,   5,   5,   0,  -5,
          0,   0,   5,   5,   5,   5,   0,  -5,
        -10,   5,   5,   5,   5,   5,   0, -10,
        -10,   0,   5,   0,   0,   0,   0, -10,
        -20, -10, -10,  -5,  -5, -10, -10, -20,
    ],
    "K": [
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -30, -40, -40, -50, -50, -40, -40, -30,
        -20, -30, -30, -40, -40, -30, -30, -20,
        -10, -20, -20, -20, -20, -20, -20, -10,
         20,  20,   0,   0,   0,   0,  20,  20,
         20,  30,  10,   0,   0,  10,  30,  20,
    ],
}
_KING_END = [
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10,   0,   0, -10, -20, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  30,  40,  40,  30, -10, -30,
    -30, -10,  20,  30,  30,  20, -10, -30,
    -30, -30,   0,   0,   0,   0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
]

PHASE_WEIGHT = {"N": 1, "B": 1, "R": 2, "Q": 4}
MAX_PHASE = 24
BISHOP_PAIR = 30


def _build(table, value):
    """Map a diagram-ordered table onto mailbox squares for both colours."""
    white = [0] * 120
    black = [0] * 120
    for s in SQUARES:
        f, r = file_of(s), rank_of(s)
        white[s] = value + table[(7 - r) * 8 + f]
        black[s] = value + table[r * 8 + f]
    return white, black


# PST[piece_char][square] = material + positional bonus for that piece's owner.
PST = {}
for _kind, _table in _PST.items():
    PST[_kind], PST[_kind.lower()] = _build(_table, PIECE_VALUE[_kind])
KING_END = {}
KING_END["K"], KING_END["k"] = _build(_KING_END, 0)


def evaluate(board) -> int:
    """Score from the side to move's point of view (positive = good for them)."""
    b = board.sq
    white_score = black_score = 0
    phase = 0
    white_bishops = black_bishops = 0
    for s in SQUARES:
        p = b[s]
        if p == "." or p == "K" or p == "k":
            continue
        if p.isupper():
            white_score += PST[p][s]
            if p == "B":
                white_bishops += 1
        else:
            black_score += PST[p][s]
            if p == "b":
                black_bishops += 1
        phase += PHASE_WEIGHT.get(p.upper(), 0)

    phase = min(phase, MAX_PHASE)
    wk, bk = board.king_sq[True], board.king_sq[False]
    white_score += (PST["K"][wk] * phase + KING_END["K"][wk] * (MAX_PHASE - phase)) // MAX_PHASE
    black_score += (PST["k"][bk] * phase + KING_END["k"][bk] * (MAX_PHASE - phase)) // MAX_PHASE
    if white_bishops >= 2:
        white_score += BISHOP_PAIR
    if black_bishops >= 2:
        black_score += BISHOP_PAIR

    score = white_score - black_score
    return score if board.white else -score
