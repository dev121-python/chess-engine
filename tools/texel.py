"""Texel tuning: fit the evaluation's parameters to game results.

Idea (Peter Österlund, 2014): turn the evaluation into a win probability
with a sigmoid, then adjust every parameter to minimise the squared error
between that probability and the actual result of the game the position
came from. The evaluation is linear in its parameters, so this is
essentially logistic regression, solved here with Adam on numpy arrays.

    python -m tools.texel data/selfplay.txt            # tune and rewrite engine/params.py
    python -m tools.texel data/selfplay.txt --dry-run  # just report the loss

Needs numpy (the engine itself does not).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from engine.board import Board  # noqa: E402
from engine.evaluate import MAX_PHASE, features  # noqa: E402
from engine.params import PARAMS  # noqa: E402
from tools.params_io import INDEX, NAMES, write_params  # noqa: E402


class Dataset:
    """Positions as a sparse feature matrix (COO triplets) plus phase and result."""

    def __init__(self, rows, cols, vals, phase, result, score=None):
        self.rows = np.asarray(rows, dtype=np.int64)
        self.cols = np.asarray(cols, dtype=np.int64)
        self.vals = np.asarray(vals, dtype=np.float64)
        self.mg_w = np.asarray(phase, dtype=np.float64) / MAX_PHASE  # weight of the mg score
        self.result = np.asarray(result, dtype=np.float64)
        self.score = None if score is None else np.asarray(score, dtype=np.float64)
        self.target = self.result  # replaced by set_target() when blending in search scores
        self.n = len(self.result)

    def set_target(self, lam: float, k: float):
        """target = lam * game result + (1 - lam) * win probability of the search score."""
        if self.score is None or lam >= 1:
            self.target = self.result
        else:
            self.target = lam * self.result + (1 - lam) * sigmoid(self.score, k)

    def evals(self, w_mg, w_eg):
        """White-view evaluation of every position."""
        mg = np.bincount(self.rows, weights=self.vals * w_mg[self.cols], minlength=self.n)
        eg = np.bincount(self.rows, weights=self.vals * w_eg[self.cols], minlength=self.n)
        return mg * self.mg_w + eg * (1 - self.mg_w)

    def back(self, g):
        """Gradient of sum(g * evals) with respect to (w_mg, w_eg)."""
        f = len(NAMES)
        gm = np.bincount(self.cols, weights=self.vals * (g * self.mg_w)[self.rows], minlength=f)
        ge = np.bincount(self.cols, weights=self.vals * (g * (1 - self.mg_w))[self.rows], minlength=f)
        return gm, ge


def load(path: str, limit: int | None = None) -> tuple[Dataset, Dataset]:
    """Last 10% of the file is the validation set.

    Positions from one game sit together in the file and share its result,
    so splitting by position (not by game) would leak answers into validation.
    """
    lines = Path(path).read_text().splitlines()
    if limit:
        lines = lines[:limit]
    split = int(len(lines) * 0.9)
    parts = []
    for chunk in (lines[:split], lines[split:]):
        rows, cols, vals, phase, result, score = [], [], [], [], [], []
        for i, line in enumerate(chunk):
            fields = line.split("|")
            fen, res = fields[0], fields[1]
            if len(fields) > 2:
                score.append(float(fields[2]))
            counts, ph = features(Board(fen.strip()))
            for name, n in counts.items():
                rows.append(i)
                cols.append(INDEX[name])
                vals.append(n)
            phase.append(ph)
            result.append(float(res))
        parts.append(Dataset(rows, cols, vals, phase, result, score or None))
    return parts[0], parts[1]


def sigmoid(evals, k):
    return 1 / (1 + 10 ** (-k * evals / 400))


def loss(ds: Dataset, w_mg, w_eg, k) -> float:
    return float(np.mean((ds.target - sigmoid(ds.evals(w_mg, w_eg), k)) ** 2))


def fit_k(ds: Dataset, w_mg, w_eg) -> float:
    """Find the sigmoid scale that best fits the current evaluation."""
    evals = ds.evals(w_mg, w_eg)
    best_k, best = 1.0, float("inf")
    for k in np.arange(0.2, 3.0, 0.02):
        e = float(np.mean((ds.result - sigmoid(evals, k)) ** 2))
        if e < best:
            best_k, best = float(k), e
    return best_k


def groups(mode: str) -> np.ndarray:
    """Map each parameter to the tuned variable that moves it.

    "all": every parameter on its own (~800 variables).
    "coarse": each piece's 64 squares move together (a material value per
    piece), scalar terms on their own (~30 variables). Far less prone to
    overfitting when the data comes from only a few thousand games.
    """
    if mode == "all":
        return np.arange(len(NAMES))
    keys, out = {}, []
    for n in NAMES:
        key = n.rsplit(".", 1)[0] if n.startswith("pst.") else n
        out.append(keys.setdefault(key, len(keys)))
    return np.array(out)


def tune(train: Dataset, valid: Dataset, epochs: int, lr: float, l2: float,
         mode: str = "coarse", lam: float = 1.0):
    w0_mg = np.array([PARAMS[n][0] for n in NAMES], dtype=np.float64)
    w0_eg = np.array([PARAMS[n][1] for n in NAMES], dtype=np.float64)
    group = groups(mode)
    n_groups = int(group.max()) + 1
    print(f"tuning {2 * n_groups} variables ({mode})")
    d_mg, d_eg = np.zeros(n_groups), np.zeros(n_groups)  # offsets from the start values
    w_mg, w_eg = w0_mg.copy(), w0_eg.copy()
    k = fit_k(train, w_mg, w_eg)
    train.set_target(lam, k)
    valid.set_target(lam, k)
    print(f"K = {k:.2f}  lambda = {lam}  start loss: train {loss(train, w_mg, w_eg, k):.5f}  "
          f"valid {loss(valid, w_mg, w_eg, k):.5f}", flush=True)

    # Adam
    m = [np.zeros(n_groups), np.zeros(n_groups)]
    v = [np.zeros(n_groups), np.zeros(n_groups)]
    b1, b2, eps = 0.9, 0.999, 1e-8
    ln10 = np.log(10)
    best = (float("inf"), w_mg.copy(), w_eg.copy())
    for epoch in range(1, epochs + 1):
        evals = train.evals(w_mg, w_eg)
        p = sigmoid(evals, k)
        # d/d eval of mean((r - p)^2)
        g = -2 * (train.target - p) * p * (1 - p) * (k * ln10 / 400) / train.n
        grads = train.back(g)
        for i, (d, grad) in enumerate(((d_mg, grads[0]), (d_eg, grads[1]))):
            grad = np.bincount(group, weights=grad, minlength=n_groups) + l2 * d
            m[i] = b1 * m[i] + (1 - b1) * grad
            v[i] = b2 * v[i] + (1 - b2) * grad * grad
            mh = m[i] / (1 - b1 ** epoch)
            vh = v[i] / (1 - b2 ** epoch)
            d -= lr * mh / (np.sqrt(vh) + eps)
        w_mg, w_eg = w0_mg + d_mg[group], w0_eg + d_eg[group]
        if epoch % 50 == 0 or epoch == epochs:
            vl = loss(valid, w_mg, w_eg, k)
            if vl < best[0]:
                best = (vl, w_mg.copy(), w_eg.copy())
            print(f"epoch {epoch}: train {loss(train, w_mg, w_eg, k):.5f}  valid {vl:.5f}", flush=True)
    return best[1], best[2], k, best[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1.0, help="Adam step size in centipawns")
    ap.add_argument("--l2", type=float, default=1e-7, help="pull toward the starting values")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--mode", choices=["coarse", "all"], default="coarse",
                    help="coarse: material + scalar terms only; all: every square too")
    ap.add_argument("--lam", type=float, default=1.0,
                    help="weight of the game result vs the search score (needs relabelled data)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    train, valid = load(args.data, args.limit)
    print(f"{train.n} training / {valid.n} validation positions, features built in {time.time() - t0:.0f}s")
    if args.dry_run:
        w_mg = np.array([PARAMS[n][0] for n in NAMES], dtype=np.float64)
        w_eg = np.array([PARAMS[n][1] for n in NAMES], dtype=np.float64)
        k = fit_k(train, w_mg, w_eg)
        print(f"K = {k:.2f}  loss: train {loss(train, w_mg, w_eg, k):.5f}  valid {loss(valid, w_mg, w_eg, k):.5f}")
        return
    w_mg, w_eg, k, vl = tune(train, valid, args.epochs, args.lr, args.l2, args.mode, args.lam)
    params = {n: (w_mg[i], w_eg[i]) for i, n in enumerate(NAMES)}
    write_params(params, f"Tuned ({args.mode}, lambda {args.lam}) on {train.n} positions from {Path(args.data).name}; "
                         f"K = {k:.2f}, validation loss {vl:.5f}.")
    print(f"wrote {ROOT / 'engine' / 'params.py'}")


if __name__ == "__main__":
    main()
