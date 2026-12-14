"""Add a search score to every training position.

Game results are noisy labels: a game played at a tiny node budget is often
decided by a blunder long after the position was reached. A deeper search
score of the position itself is a much more direct target. tools/texel.py
can blend the two (--lam).

    python -m tools.relabel data/selfplay.txt data/scored.txt --nodes 3000

Output lines:  <FEN> | <result> | <score in centipawns, White's view>
"""
from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

_NODES = 3000


def _init(engine_dir: str, nodes: int):
    global _NODES, Board, Searcher
    sys.path.insert(0, engine_dir)
    from engine.board import Board  # noqa: F401
    from engine.search import Searcher  # noqa: F401
    globals()["Board"], globals()["Searcher"] = Board, Searcher
    _NODES = nodes


def _score(line: str) -> str:
    fen, result = (x.strip() for x in line.split("|")[:2])
    board = Board(fen)  # noqa: F821
    r = Searcher().search(board, max_nodes=_NODES)  # noqa: F821
    score = max(-3000, min(3000, r.score))
    if not board.white:
        score = -score
    return f"{fen} | {result} | {score}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--nodes", type=int, default=3000)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--engine-dir", default=str(ROOT), help="checkout whose engine does the scoring")
    args = ap.parse_args(argv)

    lines = Path(args.src).read_text().splitlines()
    t0 = time.time()
    with Pool(args.workers, initializer=_init, initargs=(args.engine_dir, args.nodes)) as pool, \
            open(args.dst, "w") as out:
        for i, line in enumerate(pool.imap(_score, lines, chunksize=256), 1):
            out.write(line + "\n")
            if i % 20000 == 0:
                print(f"{i}/{len(lines)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
