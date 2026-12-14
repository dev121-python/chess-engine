"""Board representation, move generation and game rules.

The board is a 10x12 "mailbox": a 120-element list where the real 8x8 board
sits in the middle and is surrounded by off-board sentinel squares. That lets
move generation walk in a direction until it hits something, without any
bounds checks.

    index = 21 + file + 10 * rank      (file 0..7 = a..h, rank 0..7 = 1..8)

so a1 = 21, h1 = 28, a8 = 91, h8 = 98.
"""
from __future__ import annotations

import random
from typing import NamedTuple, Optional

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

WHITE_PIECES = "PNBRQK"
BLACK_PIECES = "pnbrqk"
EMPTY = "."
OFFBOARD = " "

KNIGHT_DIRS = (21, 19, 12, 8, -8, -12, -19, -21)
BISHOP_DIRS = (11, 9, -9, -11)
ROOK_DIRS = (10, -10, 1, -1)
KING_DIRS = BISHOP_DIRS + ROOK_DIRS
SLIDER_DIRS = {"B": BISHOP_DIRS, "R": ROOK_DIRS, "Q": KING_DIRS}

# Castling-right bits.
WK, WQ, BK, BQ = 1, 2, 4, 8


def square(file: int, rank: int) -> int:
    return 21 + file + 10 * rank


def file_of(sq: int) -> int:
    return (sq - 21) % 10


def rank_of(sq: int) -> int:
    return (sq - 21) // 10


def square_name(sq: int) -> str:
    return "abcdefgh"[file_of(sq)] + str(rank_of(sq) + 1)


def parse_square(name: str) -> int:
    if len(name) != 2 or name[0] not in "abcdefgh" or name[1] not in "12345678":
        raise ValueError(f"bad square: {name!r}")
    return square("abcdefgh".index(name[0]), int(name[1]) - 1)


SQUARES = [square(f, r) for r in range(8) for f in range(8)]

A1, B1, C1, D1, E1, F1, G1, H1 = (square(f, 0) for f in range(8))
A8, B8, C8, D8, E8, F8, G8, H8 = (square(f, 7) for f in range(8))

# Moving from or to one of these squares removes castling rights.
CASTLE_MASK = [15] * 120
CASTLE_MASK[A1] = 15 & ~WQ
CASTLE_MASK[H1] = 15 & ~WK
CASTLE_MASK[E1] = 15 & ~(WK | WQ)
CASTLE_MASK[A8] = 15 & ~BQ
CASTLE_MASK[H8] = 15 & ~BK
CASTLE_MASK[E8] = 15 & ~(BK | BQ)

# Zobrist hashing keys (fixed seed so hashes are reproducible).
_rng = random.Random(0xC4E55)
Z_PIECE = {p: [_rng.getrandbits(64) for _ in range(120)] for p in WHITE_PIECES + BLACK_PIECES}
Z_CASTLE = [_rng.getrandbits(64) for _ in range(16)]
Z_EP = [_rng.getrandbits(64) for _ in range(120)]
Z_SIDE = _rng.getrandbits(64)


class Move(NamedTuple):
    frm: int
    to: int
    promo: str = ""  # lowercase piece letter ("q", "r", "b", "n") or ""

    def uci(self) -> str:
        return square_name(self.frm) + square_name(self.to) + self.promo

    def __str__(self) -> str:
        return self.uci()


_NULL_MOVE = Move(0, 0)


class Board:
    """A chess position plus the history needed to undo moves."""

    def __init__(self, fen: str = START_FEN):
        self.set_fen(fen)

    # ------------------------------------------------------------------ FEN

    def set_fen(self, fen: str) -> None:
        parts = fen.split()
        if len(parts) < 4:
            raise ValueError("FEN needs at least 4 fields")
        placement, side, castling, ep = parts[:4]
        try:
            halfmove = int(parts[4]) if len(parts) > 4 else 0
            fullmove = int(parts[5]) if len(parts) > 5 else 1
        except ValueError:
            raise ValueError("bad move counters in FEN") from None

        sq = [OFFBOARD] * 120
        for s in SQUARES:
            sq[s] = EMPTY
        rows = placement.split("/")
        if len(rows) != 8:
            raise ValueError("FEN board must have 8 ranks")
        for i, row in enumerate(rows):
            rank, f = 7 - i, 0
            for ch in row:
                if ch.isdigit():
                    f += int(ch)
                elif ch in WHITE_PIECES + BLACK_PIECES:
                    if f > 7:
                        raise ValueError("too many squares in FEN rank")
                    sq[square(f, rank)] = ch
                    f += 1
                else:
                    raise ValueError(f"bad FEN character {ch!r}")
            if f != 8:
                raise ValueError("FEN rank does not have 8 squares")

        if side not in ("w", "b"):
            raise ValueError("side to move must be w or b")

        rights = 0
        if castling != "-":
            for ch in castling:
                if ch not in "KQkq":
                    raise ValueError(f"bad castling flag {ch!r}")
                rights |= {"K": WK, "Q": WQ, "k": BK, "q": BQ}[ch]
        # Drop rights whose king/rook are not on their home squares.
        if sq[E1] != "K":
            rights &= ~(WK | WQ)
        if sq[H1] != "R":
            rights &= ~WK
        if sq[A1] != "R":
            rights &= ~WQ
        if sq[E8] != "k":
            rights &= ~(BK | BQ)
        if sq[H8] != "r":
            rights &= ~BK
        if sq[A8] != "r":
            rights &= ~BQ

        kings = {True: [], False: []}
        for s in SQUARES:
            if sq[s] == "K":
                kings[True].append(s)
            elif sq[s] == "k":
                kings[False].append(s)
        if len(kings[True]) != 1 or len(kings[False]) != 1:
            raise ValueError("each side needs exactly one king")

        self.sq = sq
        self.white = side == "w"
        self.castling = rights
        self.ep: Optional[int] = None if ep == "-" else parse_square(ep)
        self.halfmove = halfmove
        self.fullmove = fullmove
        self.king_sq = {True: kings[True][0], False: kings[False][0]}
        self.history: list = []
        self.hash = self._compute_hash()
        self.hash_history = [self.hash]

    def fen(self) -> str:
        rows = []
        for rank in range(7, -1, -1):
            row, empty = "", 0
            for f in range(8):
                p = self.sq[square(f, rank)]
                if p == EMPTY:
                    empty += 1
                else:
                    if empty:
                        row += str(empty)
                        empty = 0
                    row += p
            if empty:
                row += str(empty)
            rows.append(row)
        castling = "".join(
            ch for bit, ch in ((WK, "K"), (WQ, "Q"), (BK, "k"), (BQ, "q")) if self.castling & bit
        ) or "-"
        ep = square_name(self.ep) if self.ep is not None else "-"
        side = "w" if self.white else "b"
        return f"{'/'.join(rows)} {side} {castling} {ep} {self.halfmove} {self.fullmove}"

    def _compute_hash(self) -> int:
        h = 0
        for s in SQUARES:
            p = self.sq[s]
            if p != EMPTY:
                h ^= Z_PIECE[p][s]
        h ^= Z_CASTLE[self.castling]
        if self.ep is not None:
            h ^= Z_EP[self.ep]
        if not self.white:
            h ^= Z_SIDE
        return h

    def copy(self) -> "Board":
        b = Board.__new__(Board)
        b.sq = self.sq[:]
        b.white = self.white
        b.castling = self.castling
        b.ep = self.ep
        b.halfmove = self.halfmove
        b.fullmove = self.fullmove
        b.king_sq = dict(self.king_sq)
        b.history = self.history[:]
        b.hash = self.hash
        b.hash_history = self.hash_history[:]
        return b

    # ------------------------------------------------------------- attacks

    def is_attacked(self, s: int, by_white: bool) -> bool:
        """Is square `s` attacked by the given side?"""
        b = self.sq
        if by_white:
            if b[s - 9] == "P" or b[s - 11] == "P":
                return True
            knight, bishop, rook, queen, king = "N", "B", "R", "Q", "K"
        else:
            if b[s + 9] == "p" or b[s + 11] == "p":
                return True
            knight, bishop, rook, queen, king = "n", "b", "r", "q", "k"
        for d in KNIGHT_DIRS:
            if b[s + d] == knight:
                return True
        for d in KING_DIRS:
            if b[s + d] == king:
                return True
        for d in ROOK_DIRS:
            t = s + d
            while b[t] == EMPTY:
                t += d
            if b[t] == rook or b[t] == queen:
                return True
        for d in BISHOP_DIRS:
            t = s + d
            while b[t] == EMPTY:
                t += d
            if b[t] == bishop or b[t] == queen:
                return True
        return False

    def in_check(self) -> bool:
        return self.is_attacked(self.king_sq[self.white], not self.white)

    # ------------------------------------------------------ move generation

    def pseudo_moves(self, noisy_only: bool = False) -> list[Move]:
        """Moves that follow piece rules but may leave the king in check.

        With noisy_only, only captures and queen promotions are returned
        (used by quiescence search).
        """
        b = self.sq
        white = self.white
        own = WHITE_PIECES if white else BLACK_PIECES
        enemy = BLACK_PIECES if white else WHITE_PIECES
        moves: list[Move] = []
        add = moves.append

        for s in SQUARES:
            p = b[s]
            if p not in own:
                continue
            kind = p.upper()
            if kind == "P":
                self._pawn_moves(s, white, enemy, moves, noisy_only)
            elif kind == "N" or kind == "K":
                for d in KNIGHT_DIRS if kind == "N" else KING_DIRS:
                    t = s + d
                    q = b[t]
                    if q == EMPTY:
                        if not noisy_only:
                            add(Move(s, t))
                    elif q in enemy:
                        add(Move(s, t))
            else:
                for d in SLIDER_DIRS[kind]:
                    t = s + d
                    while b[t] == EMPTY:
                        if not noisy_only:
                            add(Move(s, t))
                        t += d
                    if b[t] in enemy:
                        add(Move(s, t))

        if not noisy_only and self.castling:
            self._castling_moves(moves)
        return moves

    def _pawn_moves(self, s, white, enemy, moves, noisy_only):
        b = self.sq
        fwd = 10 if white else -10
        start_rank, promo_rank = (1, 7) if white else (6, 0)
        promos = "q" if noisy_only else "qrbn"

        t = s + fwd
        if b[t] == EMPTY:
            if rank_of(t) == promo_rank:
                for pr in promos:
                    moves.append(Move(s, t, pr))
            elif not noisy_only:
                moves.append(Move(s, t))
                if rank_of(s) == start_rank and b[t + fwd] == EMPTY:
                    moves.append(Move(s, t + fwd))
        for t in (s + fwd - 1, s + fwd + 1):
            if b[t] in enemy or t == self.ep:
                if rank_of(t) == promo_rank:
                    for pr in promos:
                        moves.append(Move(s, t, pr))
                else:
                    moves.append(Move(s, t))

    def _castling_moves(self, moves):
        b, c = self.sq, self.castling
        if self.white:
            if c & WK and b[F1] == EMPTY and b[G1] == EMPTY and not (
                self.is_attacked(E1, False) or self.is_attacked(F1, False) or self.is_attacked(G1, False)
            ):
                moves.append(Move(E1, G1))
            if c & WQ and b[D1] == EMPTY and b[C1] == EMPTY and b[B1] == EMPTY and not (
                self.is_attacked(E1, False) or self.is_attacked(D1, False) or self.is_attacked(C1, False)
            ):
                moves.append(Move(E1, C1))
        else:
            if c & BK and b[F8] == EMPTY and b[G8] == EMPTY and not (
                self.is_attacked(E8, True) or self.is_attacked(F8, True) or self.is_attacked(G8, True)
            ):
                moves.append(Move(E8, G8))
            if c & BQ and b[D8] == EMPTY and b[C8] == EMPTY and b[B8] == EMPTY and not (
                self.is_attacked(E8, True) or self.is_attacked(D8, True) or self.is_attacked(C8, True)
            ):
                moves.append(Move(E8, C8))

    def legal_moves(self) -> list[Move]:
        out = []
        mover = self.white
        for m in self.pseudo_moves():
            self.push(m)
            if not self.is_attacked(self.king_sq[mover], not mover):
                out.append(m)
            self.pop()
        return out

    # ------------------------------------------------------- make / unmake

    def push(self, m: Move) -> None:
        b = self.sq
        frm, to, promo = m
        white = self.white
        piece = b[frm]
        h = self.hash

        cap_sq, captured = to, b[to]
        if (piece == "P" or piece == "p") and to == self.ep:
            cap_sq = to - 10 if white else to + 10
            captured = b[cap_sq]

        self.history.append((m, captured, cap_sq, self.castling, self.ep, self.halfmove, h))

        if captured != EMPTY:
            b[cap_sq] = EMPTY
            h ^= Z_PIECE[captured][cap_sq]
        b[frm] = EMPTY
        h ^= Z_PIECE[piece][frm]
        placed = (promo.upper() if white else promo) if promo else piece
        b[to] = placed
        h ^= Z_PIECE[placed][to]

        if piece == "K" or piece == "k":
            self.king_sq[white] = to
            if to - frm == 2 or to - frm == -2:
                rook_from, rook_to = (frm + 3, frm + 1) if to > frm else (frm - 4, frm - 1)
                rook = b[rook_from]
                b[rook_from] = EMPTY
                b[rook_to] = rook
                h ^= Z_PIECE[rook][rook_from] ^ Z_PIECE[rook][rook_to]

        h ^= Z_CASTLE[self.castling]
        self.castling &= CASTLE_MASK[frm] & CASTLE_MASK[to]
        h ^= Z_CASTLE[self.castling]

        if self.ep is not None:
            h ^= Z_EP[self.ep]
        self.ep = None
        if (piece == "P" or piece == "p") and (to - frm == 20 or to - frm == -20):
            self.ep = (frm + to) // 2
            h ^= Z_EP[self.ep]

        if piece == "P" or piece == "p" or captured != EMPTY:
            self.halfmove = 0
        else:
            self.halfmove += 1
        if not white:
            self.fullmove += 1

        self.white = not white
        h ^= Z_SIDE
        self.hash = h
        self.hash_history.append(h)

    def pop(self) -> Move:
        m, captured, cap_sq, castling, ep, halfmove, h = self.history.pop()
        self.hash_history.pop()
        self.white = white = not self.white
        if not white:
            self.fullmove -= 1
        self.castling, self.ep, self.halfmove, self.hash = castling, ep, halfmove, h
        if m is _NULL_MOVE:
            return m

        b = self.sq
        frm, to, promo = m
        piece = ("P" if white else "p") if promo else b[to]
        b[frm] = piece
        b[to] = EMPTY
        if captured != EMPTY:
            b[cap_sq] = captured
        if piece == "K" or piece == "k":
            self.king_sq[white] = frm
            if to - frm == 2:
                b[frm + 3], b[frm + 1] = b[frm + 1], EMPTY
            elif to - frm == -2:
                b[frm - 4], b[frm - 1] = b[frm - 1], EMPTY
        return m

    def push_null(self) -> None:
        """Pass the move (used by null-move pruning in search)."""
        h = self.hash
        self.history.append((_NULL_MOVE, EMPTY, 0, self.castling, self.ep, self.halfmove, h))
        if self.ep is not None:
            h ^= Z_EP[self.ep]
            self.ep = None
        if not self.white:
            self.fullmove += 1
        self.halfmove += 1
        self.white = not self.white
        self.hash = h ^ Z_SIDE
        self.hash_history.append(self.hash)

    # ------------------------------------------------------------ game end

    def repetition_count(self) -> int:
        """How many times the current position has occurred (reversible window)."""
        window = self.hash_history[-(self.halfmove + 1):]
        return window.count(self.hash)

    def insufficient_material(self) -> bool:
        minors = []
        for s in SQUARES:
            p = self.sq[s]
            if p in "PpRrQq":
                return False
            if p in "NnBb":
                minors.append((p, s))
        if len(minors) <= 1:
            return True
        # Only bishops, all on the same colour of square.
        if all(p in "Bb" for p, _ in minors):
            colours = {(file_of(s) + rank_of(s)) % 2 for _, s in minors}
            return len(colours) == 1
        return False

    def outcome(self) -> Optional[tuple[str, str]]:
        """None while the game is on, else (result, reason)."""
        if not self.legal_moves():
            if self.in_check():
                return ("0-1" if self.white else "1-0", "checkmate")
            return ("1/2-1/2", "stalemate")
        if self.insufficient_material():
            return ("1/2-1/2", "insufficient material")
        if self.halfmove >= 100:
            return ("1/2-1/2", "fifty-move rule")
        if self.repetition_count() >= 3:
            return ("1/2-1/2", "threefold repetition")
        return None

    # ---------------------------------------------------------- notation

    def parse_uci(self, text: str) -> Move:
        """Turn a UCI string like 'e2e4' or 'e7e8q' into a legal Move."""
        text = text.strip().lower()
        if len(text) not in (4, 5):
            raise ValueError(f"bad move: {text!r}")
        m = Move(parse_square(text[:2]), parse_square(text[2:4]), text[4:])
        if m not in self.legal_moves():
            raise ValueError(f"illegal move: {text}")
        return m

    def san(self, m: Move) -> str:
        """Standard algebraic notation for a legal move in this position."""
        frm, to, promo = m
        piece = self.sq[frm].upper()
        if piece == "K" and abs(to - frm) == 2:
            text = "O-O" if to > frm else "O-O-O"
        elif piece == "P":
            capture = self.sq[to] != EMPTY or to == self.ep
            text = (square_name(frm)[0] + "x" if capture else "") + square_name(to)
            if promo:
                text += "=" + promo.upper()
        else:
            capture = self.sq[to] != EMPTY
            rivals = [
                o.frm for o in self.legal_moves()
                if o.to == to and o.frm != frm and self.sq[o.frm] == self.sq[frm]
            ]
            dis = ""
            if rivals:
                if all(file_of(r) != file_of(frm) for r in rivals):
                    dis = square_name(frm)[0]
                elif all(rank_of(r) != rank_of(frm) for r in rivals):
                    dis = square_name(frm)[1]
                else:
                    dis = square_name(frm)
            text = piece + dis + ("x" if capture else "") + square_name(to)
        self.push(m)
        if self.in_check():
            text += "#" if not self.legal_moves() else "+"
        self.pop()
        return text

    def __str__(self) -> str:
        lines = []
        for rank in range(7, -1, -1):
            lines.append(f"{rank + 1} " + " ".join(self.sq[square(f, rank)] for f in range(8)))
        lines.append("  a b c d e f g h")
        return "\n".join(lines)


def perft(board: Board, depth: int) -> int:
    """Count leaf nodes of the legal move tree; the standard movegen test."""
    if depth == 0:
        return 1
    total = 0
    mover = board.white
    for m in board.pseudo_moves():
        board.push(m)
        if not board.is_attacked(board.king_sq[mover], not mover):
            total += 1 if depth == 1 else perft(board, depth - 1)
        board.pop()
    return total
