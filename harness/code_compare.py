"""Is the start written the same way after "X is likely" and after "X is unlikely"? CPU only, on the states saved by name_test.
Reader trained on line a (predict S0), applied to line b, patients held out. Centred per line, so only patient differences count.
  ratio = slope on S0 of the reader's output on b, relative to its output on a (1 = same code, 0 = other code)
  cos   = similarity of the S0 patterns of two lines, corrected for noise by split halves (1 = same direction)
Written before the run: same code -> likely/unlikely ratio and cos near 1; different codes -> clearly below.

  python -m harness.code_compare --margins margins.json --states name/states
"""
import argparse
import json
from pathlib import Path

import numpy as np

from harness.name_test import XLAY, XPOS
from harness.scope_test import ASK, HI, LO, kfit, ridge_cv

LINES = ("pending", "other_no", "own_no", "own_yes")
PAIRS = (("pending", "own_no"), ("pending", "own_yes"), ("own_no", "own_yes"), ("own_yes", "own_no"), ("pending", "other_no"))


def pattern(X, x):
    v = (X - X.mean(0)).T @ (x - x.mean())
    return v / np.linalg.norm(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--margins", default="margins.json")
    ap.add_argument("--states", default="name/states")
    a = ap.parse_args()
    M = json.loads(Path(a.margins).read_text())
    print("ratio / cos, median over the 4 asked diseases. a->b = reader trained on a, applied to b")
    for tok in ("name", "</think>", "last"):
        b = XPOS.index(tok)
        print(f"token '{tok}'\n   L" + "".join(f"{p + '->' + q:>22s}" for p, q in PAIRS))
        for L in (11, 13, 15, 17, 19):
            res = {p: [] for p in PAIRS}
            for q in ASK:
                x = np.array(M[f"cross|{q}|pending"], float)
                n, m = len(x), (x > LO) & (x < HI)
                o, folds = np.ones(n), np.random.default_rng(1).permutation(n) % 5
                F = {l: np.array(np.load(f"{a.states}/{q}__{l}.npy", mmap_mode="r")[:, XLAY.index(L), b], np.float32) for l in LINES}
                sl = lambda tr, te: kfit(x[m], ridge_cv(F[tr], x, F[te], folds)[m], o[m], o[m])      # noqa: E731
                rng, C = np.random.default_rng(0), {}
                for _ in range(30):
                    p = rng.permutation(n)
                    h = [{l: pattern(F[l][s], x[s]) for l in LINES} for s in (p[:n // 2], p[n // 2:])]
                    for u in LINES:
                        for v in LINES:
                            C.setdefault((u, v), []).append(h[0][u] @ h[1][v])
                C = {k: np.mean(v) for k, v in C.items()}
                for u, v in PAIRS:
                    res[u, v].append((sl(u, v) / sl(u, u), (C[u, v] + C[v, u]) / 2 / np.sqrt(C[u, u] * C[v, v])))
            print(f"  {L:2d}" + "".join("{:>22s}".format("%+.2f / %+.2f" % tuple(np.median(res[p], 0))) for p in PAIRS), flush=True)


if __name__ == "__main__":
    main()
