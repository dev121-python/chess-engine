"""Opening positions for engine matches.

Matches need many different starting positions, or two deterministic engines
would play the same game over and over. These are generated, not taken from
an opening book: from the start position we play 8 plies, each picked at
random among moves that a quick search rates within 40 centipawns of the best
one, and keep only positions that a deeper search calls roughly equal.

    python -m tools.openings          # regenerate tools/openings.txt
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.board import Board  # noqa: E402
from engine.search import Searcher  # noqa: E402

FILE = Path(__file__).with_name("openings.txt")
PLIES = 8
MARGIN = 40
BALANCED = 60


def load_openings() -> list[str]:
    return [line.strip() for line in FILE.read_text().splitlines() if line.strip()]


def _random_line(rng: random.Random, searcher: Searcher) -> Board | None:
    board = Board()
    for _ in range(PLIES):
        scored = []
        for m in board.legal_moves():
            board.push(m)
            r = searcher.search(board, max_depth=1)
            board.pop()
            scored.append((-r.score, m))
        if not scored:
            return None
        best = max(s for s, _ in scored)
        board.push(rng.choice([m for s, m in scored if s >= best - MARGIN]))
    return board


def _candidate(seed: int) -> str | None:
    rng = random.Random(seed)
    searcher = Searcher()
    board = _random_line(rng, searcher)
    if board is None or board.outcome():
        return None
    if abs(searcher.search(board, max_nodes=20_000).score) > BALANCED:
        return None
    return board.fen()


def generate(count: int = 400, seed: int = 2026) -> list[str]:
    from multiprocessing import Pool

    seen, fens = set(), []
    next_seed = seed * 100_000
    with Pool() as pool:
        while len(fens) < count:
            batch = range(next_seed, next_seed + 64)
            next_seed += 64
            for fen in pool.map(_candidate, batch):
                if fen is None:
                    continue
                key = fen.rsplit(" ", 2)[0]
                if key in seen or len(fens) >= count:
                    continue
                seen.add(key)
                fens.append(fen)
            print(f"{len(fens)}/{count}", flush=True)
    return fens


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    FILE.write_text("\n".join(generate(n)) + "\n")
    print(f"wrote {n} openings to {FILE}")
