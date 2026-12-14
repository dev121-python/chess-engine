"""Search: iterative-deepening negamax with alpha-beta pruning.

Techniques used (each is a small, well-known idea):
- transposition table keyed by Zobrist hash
- principal variation search (null-window re-searches)
- null-move pruning
- check extension
- quiescence search over captures, so the engine does not stop mid-exchange
- move ordering: TT move, MVV-LVA captures, killer moves, history heuristic
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from .board import Board, Move
from .evaluate import PIECE_VALUE, evaluate

MATE = 100_000
MATE_BOUND = MATE - 1000  # scores beyond this are "mate in N"
INF = MATE + 1

EXACT, LOWER, UPPER = 0, 1, 2
TT_MAX_ENTRIES = 2_000_000

_VICTIM = {p: PIECE_VALUE[p.upper()] for p in "PNBRQKpnbrqk"}
_VICTIM["K"] = _VICTIM["k"] = 0


class _TimeUp(Exception):
    pass


@dataclass
class SearchInfo:
    depth: int
    score: int
    nodes: int
    time: float
    pv: list[Move] = field(default_factory=list)

    @property
    def mate_in(self) -> Optional[int]:
        """Moves to mate (negative if being mated), or None."""
        if abs(self.score) < MATE_BOUND:
            return None
        plies = MATE - abs(self.score)
        moves = (plies + 1) // 2
        return moves if self.score > 0 else -moves


@dataclass
class SearchResult:
    move: Optional[Move]
    score: int
    depth: int
    nodes: int
    time: float
    pv: list[Move]

    @property
    def mate_in(self) -> Optional[int]:
        return SearchInfo(self.depth, self.score, self.nodes, self.time).mate_in


class Searcher:
    def __init__(self):
        self.tt: dict[int, tuple] = {}
        self.nodes = 0
        self.deadline = float("inf")
        self.node_limit = float("inf")
        self.killers: list[list[Optional[Move]]] = []
        self.history: dict[tuple[str, int], int] = {}

    # ------------------------------------------------------------- public

    def search(
        self,
        board: Board,
        max_depth: int = 64,
        movetime: Optional[float] = None,
        max_nodes: Optional[int] = None,
        on_info: Optional[Callable[[SearchInfo], None]] = None,
    ) -> SearchResult:
        """Search the position and return the best move found.

        Stops after `max_depth` plies, `movetime` seconds or roughly
        `max_nodes` nodes, whichever comes first. Depth 1 is always completed so a legal move is always returned.
        """
        board = board.copy()
        start = time.perf_counter()
        self.nodes = 0
        self.killers = [[None, None] for _ in range(128)]
        self.history = {}
        if len(self.tt) > TT_MAX_ENTRIES:
            self.tt.clear()

        legal = board.legal_moves()
        if not legal:
            score = -MATE if board.in_check() else 0
            return SearchResult(None, score, 0, 0, 0.0, [])

        best_move, best_score, depth_done, pv = legal[0], 0, 0, [legal[0]]
        for depth in range(1, max_depth + 1):
            # Never let the clock abort depth 1.
            self.deadline = start + movetime if (movetime and depth > 1) else float("inf")
            self.node_limit = max_nodes if (max_nodes and depth > 1) else float("inf")
            try:
                score = self._negamax(board, depth, -INF, INF, 0, True)
            except _TimeUp:
                break
            entry = self.tt.get(board.hash)
            if entry and entry[3] is not None:
                best_move = entry[3]
            best_score, depth_done = score, depth
            pv = self._extract_pv(board, depth)
            if on_info:
                on_info(SearchInfo(depth, score, self.nodes, time.perf_counter() - start, pv))
            if abs(score) >= MATE_BOUND:
                break  # found a forced mate; deeper search won't change that
            if movetime and time.perf_counter() - start > movetime * 0.5:
                break  # next iteration would almost certainly not finish

        return SearchResult(best_move, best_score, depth_done, self.nodes,
                            time.perf_counter() - start, pv)

    # ----------------------------------------------------------- internals

    def _check_time(self):
        if self.nodes > self.node_limit or time.perf_counter() > self.deadline:
            raise _TimeUp

    def _negamax(self, board: Board, depth: int, alpha: int, beta: int, ply: int,
                 allow_null: bool) -> int:
        self.nodes += 1
        if self.nodes & 1023 == 0:
            self._check_time()

        if ply > 0:
            # Draw by fifty-move rule or repetition (one repeat is enough inside search).
            if board.halfmove >= 100:
                return 0
            window = board.hash_history[-(board.halfmove + 1):-1]
            if board.hash in window:
                return 0
            # Mate-distance pruning.
            alpha = max(alpha, -MATE + ply)
            beta = min(beta, MATE - ply - 1)
            if alpha >= beta:
                return alpha

        in_check = board.in_check()
        if in_check:
            depth += 1
        if depth <= 0:
            return self._quiesce(board, alpha, beta, ply)

        # Transposition table probe.
        tt_move = None
        entry = self.tt.get(board.hash)
        if entry:
            e_depth, e_score, e_flag, tt_move = entry
            if ply > 0 and e_depth >= depth:
                e_score = _score_from_tt(e_score, ply)
                if e_flag == EXACT:
                    return e_score
                if e_flag == LOWER and e_score >= beta:
                    return e_score
                if e_flag == UPPER and e_score <= alpha:
                    return e_score

        # Null-move pruning: if passing still beats beta, this node is too good.
        if (allow_null and not in_check and depth >= 3 and ply > 0
                and beta < MATE_BOUND and _has_pieces(board)):
            board.push_null()
            r = 3 if depth >= 6 else 2
            score = -self._negamax(board, depth - 1 - r, -beta, -beta + 1, ply + 1, False)
            board.pop()
            if score >= beta:
                return beta

        mover = board.white
        moves = self._order(board, board.pseudo_moves(), tt_move, ply)
        alpha_orig = alpha
        best_score, best_move = -INF, None
        legal = 0

        for m in moves:
            board.push(m)
            if board.is_attacked(board.king_sq[mover], not mover):
                board.pop()
                continue
            legal += 1
            if legal == 1:
                score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1, True)
            else:
                score = -self._negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1, True)
                if alpha < score < beta:
                    score = -self._negamax(board, depth - 1, -beta, -alpha, ply + 1, True)
            board.pop()

            if score > best_score:
                best_score, best_move = score, m
                if score > alpha:
                    alpha = score
                    if alpha >= beta:
                        if board.sq[m.to] == "." and not m.promo:
                            self._record_quiet_cutoff(board, m, depth, ply)
                        break

        if legal == 0:
            return -MATE + ply if in_check else 0

        flag = UPPER if best_score <= alpha_orig else LOWER if best_score >= beta else EXACT
        self.tt[board.hash] = (depth, _score_to_tt(best_score, ply), flag, best_move)
        return best_score

    def _quiesce(self, board: Board, alpha: int, beta: int, ply: int) -> int:
        self.nodes += 1
        if self.nodes & 1023 == 0:
            self._check_time()

        stand_pat = evaluate(board)
        if stand_pat >= beta:
            return stand_pat
        if stand_pat > alpha:
            alpha = stand_pat

        mover = board.white
        moves = board.pseudo_moves(noisy_only=True)
        moves.sort(key=lambda m: self._capture_score(board, m), reverse=True)
        for m in moves:
            board.push(m)
            if board.is_attacked(board.king_sq[mover], not mover):
                board.pop()
                continue
            score = -self._quiesce(board, -beta, -alpha, ply + 1)
            board.pop()
            if score >= beta:
                return score
            if score > alpha:
                alpha = score
        return alpha

    # ---------------------------------------------------------- ordering

    def _capture_score(self, board: Board, m: Move) -> int:
        victim = board.sq[m.to]
        value = _VICTIM.get(victim, 0) if victim != "." else (100 if m.to == board.ep else 0)
        if m.promo:
            value += PIECE_VALUE[m.promo.upper()]
        attacker = PIECE_VALUE[board.sq[m.frm].upper()]
        return value * 10 - attacker // 10

    def _order(self, board: Board, moves: list[Move], tt_move, ply: int) -> list[Move]:
        killers = self.killers[ply] if ply < len(self.killers) else (None, None)
        b = board.sq

        def key(m: Move) -> int:
            if m == tt_move:
                return 10_000_000
            if b[m.to] != "." or m.promo or (m.to == board.ep and b[m.frm] in "Pp"):
                return 1_000_000 + self._capture_score(board, m)
            if m == killers[0]:
                return 900_000
            if m == killers[1]:
                return 800_000
            return self.history.get((b[m.frm], m.to), 0)

        return sorted(moves, key=key, reverse=True)

    def _record_quiet_cutoff(self, board: Board, m: Move, depth: int, ply: int) -> None:
        if ply < len(self.killers):
            k = self.killers[ply]
            if k[0] != m:
                k[1], k[0] = k[0], m
        key = (board.sq[m.frm], m.to)
        self.history[key] = min(self.history.get(key, 0) + depth * depth, 500_000)

    def _extract_pv(self, board: Board, depth: int) -> list[Move]:
        pv, seen = [], set()
        b = board.copy()
        for _ in range(depth):
            entry = self.tt.get(b.hash)
            if not entry or entry[3] is None or b.hash in seen:
                break
            m = entry[3]
            if m not in b.legal_moves():
                break
            seen.add(b.hash)
            pv.append(m)
            b.push(m)
        return pv


def _has_pieces(board: Board) -> bool:
    """Side to move has something besides pawns and king (null move is unsafe otherwise)."""
    pieces = "NBRQ" if board.white else "nbrq"
    return any(p in pieces for p in board.sq)


def _score_to_tt(score: int, ply: int) -> int:
    if score >= MATE_BOUND:
        return score + ply
    if score <= -MATE_BOUND:
        return score - ply
    return score


def _score_from_tt(score: int, ply: int) -> int:
    if score >= MATE_BOUND:
        return score - ply
    if score <= -MATE_BOUND:
        return score + ply
    return score
