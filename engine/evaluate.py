"""Static evaluation.

Every term has a middlegame and an endgame value, blended by how much
material is left ("tapered" evaluation). All the numbers live in params.py,
where tools/texel.py can tune them.

Terms:
  - material + piece-square tables (where each piece likes to stand)
  - pawn structure: passed pawns by rank, doubled pawns, isolated pawns
  - bishop pair, rooks on open and semi-open files
  - mobility: squares each knight, bishop, rook and queen can move to
  - king safety: pawn shield in front of the king, king on a file with no own pawns
  - tempo: a small bonus for having the move

`evaluate` is the fast version the search calls. `features` returns the same
evaluation as counts per parameter, which is what the tuner needs; a test
checks that the two always agree.
"""
from __future__ import annotations

from .board import BISHOP_DIRS, KING_DIRS, KNIGHT_DIRS, ROOK_DIRS, SQUARES, file_of, rank_of
from .params import PARAMS

PIECE_VALUE = {"P": 100, "N": 320, "B": 330, "R": 500, "Q": 900, "K": 0}  # for move ordering
PHASE_WEIGHT = {"N": 1, "B": 1, "R": 2, "Q": 4}
MAX_PHASE = 24
_SLIDES = {"B": BISHOP_DIRS, "R": ROOK_DIRS, "Q": KING_DIRS}


def _sq64(s: int, white: bool) -> str:
    """Name of the square from the piece owner's point of view (black is mirrored)."""
    f, r = file_of(s), rank_of(s)
    return "abcdefgh"[f] + str((r if white else 7 - r) + 1)


# Piece-square tables on mailbox squares, indexed by piece character.
# Values are from the piece owner's point of view.
PST_MG: dict[str, list[int]] = {}
PST_EG: dict[str, list[int]] = {}
for _k in "PNBRQK":
    for _p, _white in ((_k, True), (_k.lower(), False)):
        PST_MG[_p] = [0] * 120
        PST_EG[_p] = [0] * 120
        for _s in SQUARES:
            PST_MG[_p][_s], PST_EG[_p][_s] = PARAMS[f"pst.{_k}.{_sq64(_s, _white)}"]

PASSED_MG = [0] * 8
PASSED_EG = [0] * 8
for _r in range(1, 7):
    PASSED_MG[_r], PASSED_EG[_r] = PARAMS[f"passed.{_r}"]
DOUBLED_MG, DOUBLED_EG = PARAMS["doubled"]
ISOLATED_MG, ISOLATED_EG = PARAMS["isolated"]
BPAIR_MG, BPAIR_EG = PARAMS["bishop_pair"]
ROOK_OPEN_MG, ROOK_OPEN_EG = PARAMS["rook_open"]
ROOK_SEMI_MG, ROOK_SEMI_EG = PARAMS["rook_semi_open"]
MOB_MG = {k: PARAMS[f"mobility.{k}"][0] for k in "NBRQ"}
MOB_EG = {k: PARAMS[f"mobility.{k}"][1] for k in "NBRQ"}
SHIELD1_MG, SHIELD1_EG = PARAMS["shield.1"]
SHIELD2_MG, SHIELD2_EG = PARAMS["shield.2"]
KOPEN_MG, KOPEN_EG = PARAMS["king_open_file"]
TEMPO_MG, TEMPO_EG = PARAMS["tempo"]


def _mobility(b, s: int, kind: str, enemy: str) -> int:
    n = 0
    if kind == "N":
        for d in KNIGHT_DIRS:
            q = b[s + d]
            if q == "." or q in enemy:
                n += 1
        return n
    for d in _SLIDES[kind]:
        t = s + d
        while b[t] == ".":
            n += 1
            t += d
        if b[t] in enemy:
            n += 1
    return n


def _scan(board):
    """Walk the board once and collect everything both functions need."""
    b = board.sq
    info = {
        "pieces": [],                   # (piece, square)
        "pawns": {True: [], False: []},
        "pawn_files": {True: [0] * 10, False: [0] * 10},  # index file + 1
        "min_rank": [9] * 10,           # lowest white pawn per file
        "max_rank": [-1] * 10,          # highest black pawn per file
        "phase": 0,
    }
    for s in SQUARES:
        p = b[s]
        if p == ".":
            continue
        info["pieces"].append((p, s))
        white = p < "a"
        kind = p.upper()
        if kind == "P":
            f, r = file_of(s) + 1, rank_of(s)
            info["pawns"][white].append(s)
            info["pawn_files"][white][f] += 1
            if white and r < info["min_rank"][f]:
                info["min_rank"][f] = r
            if not white and r > info["max_rank"][f]:
                info["max_rank"][f] = r
        elif kind != "K":
            info["phase"] += PHASE_WEIGHT[kind]
    info["phase"] = min(info["phase"], MAX_PHASE)
    return info


def _pawn_terms(info, white: bool):
    """Yield (term, count) for one side's pawn structure."""
    files = info["pawn_files"][white]
    for s in info["pawns"][white]:
        f, r = file_of(s) + 1, rank_of(s)
        if files[f - 1] == 0 and files[f + 1] == 0:
            yield "isolated", 1
        if white:
            mr = info["max_rank"]
            if mr[f - 1] <= r and mr[f] <= r and mr[f + 1] <= r:
                yield f"passed.{r}", 1
        else:
            mr = info["min_rank"]
            if mr[f - 1] >= r and mr[f] >= r and mr[f + 1] >= r:
                yield f"passed.{7 - r}", 1
    for f in range(1, 9):
        if files[f] > 1:
            yield "doubled", files[f] - 1


def _king_terms(board, info, white: bool):
    b = board.sq
    k = board.king_sq[white]
    pawn, d = ("P", 1) if white else ("p", -1)
    shield1 = (b[k + 9 * d] == pawn) + (b[k + 10 * d] == pawn) + (b[k + 11 * d] == pawn)
    shield2 = (b[k + 19 * d] == pawn) + (b[k + 20 * d] == pawn) + (b[k + 21 * d] == pawn)
    if shield1:
        yield "shield.1", shield1
    if shield2:
        yield "shield.2", shield2
    # k + 19*d etc. can leave the board for a king on the edge rank; those
    # cells are padding and never hold a pawn, so the count is still right.
    if info["pawn_files"][white][file_of(k) + 1] == 0:
        yield "king_open_file", 1


def evaluate(board) -> int:
    """Score in centipawns from the side to move's point of view.

    Written out longhand for speed; `features` is the readable twin.
    """
    b = board.sq
    mg = eg = phase = 0
    w_files = [0] * 10
    b_files = [0] * 10
    w_min = [9] * 10   # lowest white pawn rank per file (index file + 1)
    b_max = [-1] * 10  # highest black pawn rank per file
    w_pawns = []
    b_pawns = []
    w_rooks = []
    b_rooks = []
    w_bishops = b_bishops = 0

    for s in SQUARES:
        p = b[s]
        if p == ".":
            continue
        if p < "a":  # white
            mg += PST_MG[p][s]
            eg += PST_EG[p][s]
            if p == "P":
                f = (s - 21) % 10 + 1
                r = (s - 21) // 10
                w_pawns.append(s)
                w_files[f] += 1
                if r < w_min[f]:
                    w_min[f] = r
                continue
            if p == "K":
                continue
            phase += PHASE_WEIGHT[p]
            n = 0
            if p == "N":
                for d in KNIGHT_DIRS:
                    q = b[s + d]
                    if q == "." or q > "a":
                        n += 1
            else:
                for d in _SLIDES[p]:
                    t = s + d
                    while b[t] == ".":
                        n += 1
                        t += d
                    if b[t] > "a":
                        n += 1
                if p == "B":
                    w_bishops += 1
                elif p == "R":
                    w_rooks.append(s)
            mg += MOB_MG[p] * n
            eg += MOB_EG[p] * n
        else:  # black
            mg -= PST_MG[p][s]
            eg -= PST_EG[p][s]
            if p == "p":
                f = (s - 21) % 10 + 1
                r = (s - 21) // 10
                b_pawns.append(s)
                b_files[f] += 1
                if r > b_max[f]:
                    b_max[f] = r
                continue
            if p == "k":
                continue
            kind = p.upper()
            phase += PHASE_WEIGHT[kind]
            n = 0
            if p == "n":
                for d in KNIGHT_DIRS:
                    q = b[s + d]
                    if q == "." or "A" < q < "Z":
                        n += 1
            else:
                for d in _SLIDES[kind]:
                    t = s + d
                    while b[t] == ".":
                        n += 1
                        t += d
                    if "A" < b[t] < "Z":
                        n += 1
                if p == "b":
                    b_bishops += 1
                elif p == "r":
                    b_rooks.append(s)
            mg -= MOB_MG[kind] * n
            eg -= MOB_EG[kind] * n

    # Pawn structure.
    for s in w_pawns:
        f = (s - 21) % 10 + 1
        r = (s - 21) // 10
        if w_files[f - 1] == 0 and w_files[f + 1] == 0:
            mg += ISOLATED_MG
            eg += ISOLATED_EG
        if b_max[f - 1] <= r and b_max[f] <= r and b_max[f + 1] <= r:
            mg += PASSED_MG[r]
            eg += PASSED_EG[r]
    for s in b_pawns:
        f = (s - 21) % 10 + 1
        r = (s - 21) // 10
        if b_files[f - 1] == 0 and b_files[f + 1] == 0:
            mg -= ISOLATED_MG
            eg -= ISOLATED_EG
        if w_min[f - 1] >= r and w_min[f] >= r and w_min[f + 1] >= r:
            mg -= PASSED_MG[7 - r]
            eg -= PASSED_EG[7 - r]
    for f in range(1, 9):
        if w_files[f] > 1:
            mg += DOUBLED_MG * (w_files[f] - 1)
            eg += DOUBLED_EG * (w_files[f] - 1)
        if b_files[f] > 1:
            mg -= DOUBLED_MG * (b_files[f] - 1)
            eg -= DOUBLED_EG * (b_files[f] - 1)

    # Rooks on open / semi-open files.
    for s in w_rooks:
        f = (s - 21) % 10 + 1
        if w_files[f] == 0:
            if b_files[f] == 0:
                mg += ROOK_OPEN_MG
                eg += ROOK_OPEN_EG
            else:
                mg += ROOK_SEMI_MG
                eg += ROOK_SEMI_EG
    for s in b_rooks:
        f = (s - 21) % 10 + 1
        if b_files[f] == 0:
            if w_files[f] == 0:
                mg -= ROOK_OPEN_MG
                eg -= ROOK_OPEN_EG
            else:
                mg -= ROOK_SEMI_MG
                eg -= ROOK_SEMI_EG

    if w_bishops >= 2:
        mg += BPAIR_MG
        eg += BPAIR_EG
    if b_bishops >= 2:
        mg -= BPAIR_MG
        eg -= BPAIR_EG

    # King safety.
    k = board.king_sq[True]
    n1 = (b[k + 9] == "P") + (b[k + 10] == "P") + (b[k + 11] == "P")
    n2 = (b[k + 19] == "P") + (b[k + 20] == "P") + (b[k + 21] == "P")
    mg += SHIELD1_MG * n1 + SHIELD2_MG * n2
    eg += SHIELD1_EG * n1 + SHIELD2_EG * n2
    if w_files[(k - 21) % 10 + 1] == 0:
        mg += KOPEN_MG
        eg += KOPEN_EG
    k = board.king_sq[False]
    n1 = (b[k - 9] == "p") + (b[k - 10] == "p") + (b[k - 11] == "p")
    n2 = (b[k - 19] == "p") + (b[k - 20] == "p") + (b[k - 21] == "p")
    mg -= SHIELD1_MG * n1 + SHIELD2_MG * n2
    eg -= SHIELD1_EG * n1 + SHIELD2_EG * n2
    if b_files[(k - 21) % 10 + 1] == 0:
        mg -= KOPEN_MG
        eg -= KOPEN_EG

    if board.white:
        mg += TEMPO_MG
        eg += TEMPO_EG
    else:
        mg -= TEMPO_MG
        eg -= TEMPO_EG

    if phase > MAX_PHASE:
        phase = MAX_PHASE
    score = (mg * phase + eg * (MAX_PHASE - phase)) // MAX_PHASE
    return score if board.white else -score


_SCALAR = {name: PARAMS[name] for name in PARAMS if not name.startswith("pst.")}


def features(board) -> tuple[dict[str, int], int]:
    """The evaluation as {parameter name: count (White minus Black)} plus the phase.

    evaluate(board) == taper(sum(count * value)) for White to move; see texel.py.
    """
    b = board.sq
    info = _scan(board)
    counts: dict[str, int] = {}

    def add(name, n):
        counts[name] = counts.get(name, 0) + n

    bishops = {True: 0, False: 0}
    pawn_files = info["pawn_files"]
    for p, s in info["pieces"]:
        white = p < "a"
        sign = 1 if white else -1
        kind = p.upper()
        add(f"pst.{kind}.{_sq64(s, white)}", sign)
        if kind == "P" or kind == "K":
            continue
        add(f"mobility.{kind}", sign * _mobility(b, s, kind, "pnbrqk" if white else "PNBRQK"))
        if kind == "B":
            bishops[white] += 1
        elif kind == "R":
            f = file_of(s) + 1
            if pawn_files[white][f] == 0:
                add("rook_open" if pawn_files[not white][f] == 0 else "rook_semi_open", sign)

    for white in (True, False):
        sign = 1 if white else -1
        if bishops[white] >= 2:
            add("bishop_pair", sign)
        for term, n in _pawn_terms(info, white):
            add(term, sign * n)
        for term, n in _king_terms(board, info, white):
            add(term, sign * n)
    add("tempo", 1 if board.white else -1)
    return {k: v for k, v in counts.items() if v}, info["phase"]
