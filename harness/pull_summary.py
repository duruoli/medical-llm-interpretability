"""Pull per cell from a diagnose margins.jsonl (any domain). CPU, numpy only.

Per cell (test x wording x side), mid-prior cases (no-result P(Yes) in PB_RANGE): straight line of F on B.
  p      = 1 - slope              (share of the start that does not reach the final belief)
  move   = mean push F - B
  spread = SD(F) / SD(B)
  r_sd   = SD of the residual around the line, in units of SD(B)
Medians per side, plus the share of cases that are mid-prior per test (enough of them is the precondition).

  python -m harness.pull_summary results/diagnose_fault/Llama-3.1-8B-Instruct/margins.jsonl [more ...]
"""
import argparse
import json
import math

import numpy as np

LO, HI = math.log(.02 / .98), math.log(.95 / .05)


def cells(rows):
    tests = sorted({t for r in rows for t in r["tests"]})
    out, mid_share = {}, {}
    for t in tests:
        rs = [r["tests"][t] for r in rows if t in r["tests"]]
        B = np.array([x["B"] for x in rs])
        mid = (B > LO) & (B < HI)
        mid_share[t] = (int(mid.sum()), len(B))
        pairs = sorted({k for x in rs for k in x if isinstance(x.get(k), dict)})
        for w in pairs:
            for side in "PN":
                F = np.array([x[w][side] for x in rs])[mid]
                b = B[mid]
                if len(b) < 8 or b.var() < 1e-6:
                    continue
                sl = np.cov(b, F, bias=True)[0, 1] / b.var()
                res = F - F.mean() - sl * (b - b.mean())
                out[(t, w, side)] = {"n": len(b), "p": 1 - sl, "move": float((F - b).mean()),
                                     "spread": float(F.std() / b.std()), "r_sd": float(res.std() / b.std())}
    return out, mid_share


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("margins", nargs="+")
    a = ap.parse_args()
    for path in a.margins:
        rows = [json.loads(l) for l in open(path)]
        cs, ms = cells(rows)
        print(f"=== {path}  ({len(rows)} cases)")
        print("  mid-prior cases per test: " + "  ".join(f"{t} {k}/{n}" for t, (k, n) in ms.items()))
        for side in "PN":
            v = [c for (t, w, s), c in cs.items() if s == side]
            if not v:
                continue
            med = lambda k: float(np.median([c[k] for c in v]))
            print(f"  side {side}: {len(v)} cells  median p {med('p'):+.2f}  move {med('move'):+.2f}  "
                  f"spread {med('spread'):.2f}  r_sd {med('r_sd'):.2f}")
        print(f"  {'cell':40s}  n    p     move   spread r_sd")
        for (t, w, s), c in sorted(cs.items()):
            print(f"  {t + '/' + w + '/' + s:40s} {c['n']:3d} {c['p']:+.2f} {c['move']:+6.2f}  {c['spread']:.2f}  {c['r_sd']:.2f}")
        print()


if __name__ == "__main__":
    main()
