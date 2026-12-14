"""Play two UCI engines against each other and estimate the Elo difference.

A small cutechess-cli. Each opening is played twice with colours swapped, so
neither engine gets the luckier side of a position. Our own Board enforces
the rules and decides the result.

Usage:
    python -m tools.match --a "python -m engine.uci" --b "python -m engine.uci" \
        --games 200 --nodes 4000

To test a change against the last commit, check the baseline out in a worktree:
    git worktree add ../baseline HEAD
    python -m tools.match --b "python -m engine.uci" --b-cwd ../baseline ...
"""
from __future__ import annotations

import argparse
import math
import random
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.board import Board  # noqa: E402
from tools.openings import load_openings  # noqa: E402

MAX_PLIES = 300
RESIGN_SCORE, RESIGN_PLIES = 1000, 6  # both sides agree someone is winning big
DRAW_SCORE, DRAW_PLIES, DRAW_AFTER = 10, 12, 80


class UciEngine:
    def __init__(self, cmd: str, cwd: str | None, name: str):
        self.name = name
        self.proc = subprocess.Popen(
            shlex.split(cmd), cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self._send("uci")
        self._wait_for("uciok")

    def _send(self, line: str):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _wait_for(self, token: str) -> list[str]:
        lines = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"engine {self.name} exited")
            lines.append(line.strip())
            if line.startswith(token):
                return lines

    def new_game(self):
        self._send("ucinewgame")
        self._send("isready")
        self._wait_for("readyok")

    def go(self, fen: str, moves: list[str], limit: str) -> tuple[str, int | None]:
        """Return (bestmove, score in centipawns from the mover's view)."""
        pos = f"position fen {fen}" + (" moves " + " ".join(moves) if moves else "")
        self._send(pos)
        self._send(f"go {limit}")
        score = None
        for line in self._wait_for("bestmove"):
            parts = line.split()
            if parts[0] == "info" and "score" in parts:
                i = parts.index("score")
                kind, val = parts[i + 1], int(parts[i + 2])
                score = val if kind == "cp" else (100_000 if val > 0 else -100_000)
        return line.split()[1], score

    def close(self):
        try:
            self._send("quit")
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


@dataclass
class GameResult:
    opening: int
    a_white: bool
    result: str      # "1-0", "0-1", "1/2-1/2"
    reason: str
    plies: int

    @property
    def a_score(self) -> float:
        if self.result == "1/2-1/2":
            return 0.5
        white_won = self.result == "1-0"
        return 1.0 if white_won == self.a_white else 0.0


def play_game(white: UciEngine, black: UciEngine, fen: str, limit: str) -> tuple[str, str, int]:
    board = Board(fen)
    start_fen = board.fen()
    moves: list[str] = []
    scores: list[int | None] = []  # each from White's point of view
    white.new_game()
    black.new_game()
    while True:
        outcome = board.outcome()
        if outcome:
            return outcome[0], outcome[1], len(moves)
        if len(moves) >= MAX_PLIES:
            return "1/2-1/2", "max length", len(moves)

        engine = white if board.white else black
        uci, score = engine.go(start_fen, moves, limit)
        try:
            move = board.parse_uci(uci)
        except ValueError:
            loser_white = board.white
            return ("0-1" if loser_white else "1-0"), f"illegal move {uci} by {engine.name}", len(moves)
        board.push(move)
        moves.append(uci)
        scores.append(None if score is None else (score if not board.white else -score))

        recent = scores[-RESIGN_PLIES:]
        if len(recent) == RESIGN_PLIES and all(s is not None for s in recent):
            if all(s >= RESIGN_SCORE for s in recent):
                return "1-0", "adjudicated", len(moves)
            if all(s <= -RESIGN_SCORE for s in recent):
                return "0-1", "adjudicated", len(moves)
        recent = scores[-DRAW_PLIES:]
        if (len(moves) >= DRAW_AFTER and len(recent) == DRAW_PLIES
                and all(s is not None and abs(s) <= DRAW_SCORE for s in recent)):
            return "1/2-1/2", "adjudicated draw", len(moves)


def elo_stats(results: list[GameResult]) -> dict:
    n = len(results)
    wins = sum(r.a_score == 1 for r in results)
    losses = sum(r.a_score == 0 for r in results)
    draws = n - wins - losses
    score = (wins + draws / 2) / n
    var = (wins * (1 - score) ** 2 + draws * (0.5 - score) ** 2 + losses * score ** 2) / n
    se = math.sqrt(var / n)

    def to_elo(s):
        s = min(max(s, 1e-6), 1 - 1e-6)
        return -400 * math.log10(1 / s - 1)

    elo = to_elo(score)
    lo, hi = to_elo(score - 1.96 * se), to_elo(score + 1.96 * se)
    los = 0.5 * (1 + math.erf((wins - losses) / math.sqrt(2 * (wins + losses)))) if wins + losses else 0.5
    return dict(n=n, wins=wins, draws=draws, losses=losses, score=score,
                elo=elo, elo_err=(hi - lo) / 2, los=los)


def format_stats(st: dict, a: str, b: str) -> str:
    return (f"{a} vs {b}: +{st['wins']} ={st['draws']} -{st['losses']} "
            f"({st['n']} games, score {st['score']:.1%})  "
            f"Elo {st['elo']:+.0f} ± {st['elo_err']:.0f}  LOS {st['los']:.1%}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default="python3 -m engine.uci", help="command for engine A (the candidate)")
    ap.add_argument("--b", default="python3 -m engine.uci", help="command for engine B (the baseline)")
    ap.add_argument("--a-cwd", default=str(ROOT))
    ap.add_argument("--b-cwd", default=str(ROOT))
    ap.add_argument("--a-name", default="A")
    ap.add_argument("--b-name", default="B")
    ap.add_argument("--games", type=int, default=100, help="total games (rounded up to pairs)")
    ap.add_argument("--nodes", type=int, default=4000, help="nodes per move")
    ap.add_argument("--movetime", type=int, help="ms per move (instead of --nodes)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    limit = f"movetime {args.movetime}" if args.movetime else f"nodes {args.nodes}"
    pairs = (args.games + 1) // 2
    openings = load_openings()
    rng = random.Random(args.seed)
    chosen = rng.sample(openings, pairs) if pairs <= len(openings) else [rng.choice(openings) for _ in range(pairs)]
    jobs = [(i, fen, a_white) for i, fen in enumerate(chosen) for a_white in (True, False)]

    local = threading.local()
    engines: list[UciEngine] = []
    lock = threading.Lock()

    def get_engines():
        if not hasattr(local, "a"):
            local.a = UciEngine(args.a, args.a_cwd, args.a_name)
            local.b = UciEngine(args.b, args.b_cwd, args.b_name)
            with lock:
                engines.extend([local.a, local.b])
        return local.a, local.b

    def run(job):
        idx, fen, a_white = job
        a, b = get_engines()
        white, black = (a, b) if a_white else (b, a)
        result, reason, plies = play_game(white, black, fen, limit)
        return GameResult(idx, a_white, result, reason, plies)

    results: list[GameResult] = []
    t0 = time.time()
    try:
        with ThreadPoolExecutor(args.concurrency) as pool:
            for fut in as_completed([pool.submit(run, j) for j in jobs]):
                results.append(fut.result())
                if not args.quiet and (len(results) % 10 == 0 or len(results) == len(jobs)):
                    print(f"[{len(results)}/{len(jobs)} {time.time() - t0:.0f}s] "
                          + format_stats(elo_stats(results), args.a_name, args.b_name), flush=True)
    finally:
        for e in engines:
            e.close()

    st = elo_stats(results)
    print(format_stats(st, args.a_name, args.b_name))
    reasons: dict[str, int] = {}
    for r in results:
        key = r.reason if not r.reason.startswith("illegal") else "illegal move"
        reasons[key] = reasons.get(key, 0) + 1
    print("endings:", ", ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])))
    return st


if __name__ == "__main__":
    main()
