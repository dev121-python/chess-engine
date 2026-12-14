"""Generate training positions by self-play.

Each game starts from one of the match openings, plus a few random plies so
games differ, then the engine plays itself at a small node budget. Every
quiet position (not in check, and no capture changes the static score) is
saved with the final result of its game. Those (position, result) pairs are
what Texel tuning fits the evaluation to.

    python -m tools.datagen --games 3000 --out data/selfplay.txt

Output lines:  <FEN> | <result from White's view: 1.0, 0.5 or 0.0>
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.board import Board  # noqa: E402
from engine.evaluate import evaluate  # noqa: E402
from engine.search import Searcher  # noqa: E402
from tools.openings import load_openings  # noqa: E402

SKIP_PLIES = 4       # first plies after the opening are too book-like to learn from
MAX_PLIES = 400
RESIGN_SCORE, RESIGN_PLIES = 1000, 6


def _is_quiet(board: Board, searcher: Searcher) -> bool:
    if board.in_check():
        return False
    searcher.deadline = searcher.node_limit = float("inf")
    return searcher._quiesce(board, -10**6, 10**6, 0) == evaluate(board)


def play(args: tuple[int, str, int]) -> list[str]:
    seed, opening, nodes = args
    rng = random.Random(seed)
    board = Board(opening)
    for _ in range(rng.randint(0, 4)):
        moves = board.legal_moves()
        if not moves:
            break
        board.push(rng.choice(moves))

    searcher = Searcher()
    fens: list[str] = []
    scores: list[int] = []
    result = None
    for ply in range(MAX_PLIES):
        outcome = board.outcome()
        if outcome:
            result = {"1-0": "1.0", "0-1": "0.0"}.get(outcome[0], "0.5")
            break
        if ply >= SKIP_PLIES and _is_quiet(board, searcher):
            fens.append(board.fen())
        r = searcher.search(board, max_nodes=nodes)
        white_view = r.score if board.white else -r.score
        scores.append(white_view)
        board.push(r.move)
        recent = scores[-RESIGN_PLIES:]
        if len(recent) == RESIGN_PLIES and all(s >= RESIGN_SCORE for s in recent):
            result = "1.0"
            break
        if len(recent) == RESIGN_PLIES and all(s <= -RESIGN_SCORE for s in recent):
            result = "0.0"
            break
    if result is None:
        result = "0.5"
    return [f"{fen} | {result}" for fen in fens]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=3000)
    ap.add_argument("--nodes", type=int, default=1500)
    ap.add_argument("--out", default=str(ROOT / "data" / "selfplay.txt"))
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)

    openings = load_openings()
    rng = random.Random(args.seed)
    jobs = [(args.seed * 1_000_000 + i, rng.choice(openings), args.nodes) for i in range(args.games)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0, positions = time.time(), 0
    with Pool(args.workers) as pool, out.open("w") as f:
        for i, lines in enumerate(pool.imap_unordered(play, jobs, chunksize=4), 1):
            f.write("".join(line + "\n" for line in lines))
            positions += len(lines)
            if i % 100 == 0 or i == len(jobs):
                f.flush()
                print(f"{i}/{len(jobs)} games, {positions} positions, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
