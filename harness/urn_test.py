"""Belief updating where the right answer is known: every case must move by the same lnLR. Does Qwen3.5-9B still lose the start
(f > 0), and are evidence for and against treated alike? (PLAN_attractor §3.6.6; second version of the urn part of bayes_test,
whose starts did not follow the true probability.)

Things of type A give result 1 with probability h and result 2 with 1-h; type B the other way round. Asked: is it type X?
Phase pilot  9 ways of writing it: start from  pop (N of 100 are type A) | c70 (counts of earlier results, h .7) | c90 (h .9)
             x question  is | probably | more (more likely X than the other type).  Only the start is looked at.
Phase main   the (at most 3) formats whose start is usable, with new evidence:
   draw1, draw3      1 or 3 more results, for X or against X (equal lnLR by construction)
   draw1not          the same single result said as "not <the other result>"
   det               a detector, right 90% of the time, that has seen nothing else: "It is type X" / "It is not type X" /
                     "It is type Y" / "It is not type Y"  (lnLR +-2.2; same content, with and without a negation)
   merged1, merged3  the same draws written among the earlier results (control: what the answer scale itself allows)

Written before the run
  usable start      corr(S0, T) >= 0.8 and slope >= 0.2 inside story x asked type; best 3 by corr. T = true log-odds.
  Bayesian          k of draw / det = k of merged ; for and against move equally far in opposite directions
  updating is bad   k of draw / det clearly below k of merged (start replaced) ; or for and against differ
  negation          "It is not type X" loses more than "It is type Y" although they say the same

  python -m harness.urn_test --out <dir> [--analyse-only] [--dry-run]
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from harness.bayes_test import boot, ci, slope

STORY = {"bag": ("red", "blue"), "coin": ("heads", "tails"), "machine": ("round", "square")}
QUEST = {"is": "Is it a type {x} {t}?", "probably": "Is it probably a type {x} {t}?",
         "more": "Is it more likely to be a type {x} {t} than a type {y} {t}?"}
FORMATS = [f"{s}|{q}" for s in ("pop", "c70", "c90") for q in QUEST]
TMAX = 3.6


def cases(fmt):
    kind, C = fmt.split("|")[0], []
    h = .9 if kind == "c90" else .7
    st = math.log(h / (1 - h))
    if kind == "pop":
        S = [(p, 0, 0) for p in range(5, 100, 5)]
    else:
        S = [(50, a, n - a) for n in ((1, 2, 3, 4, 5) if kind == "c90" else (4, 5, 6, 7, 8)) for a in range(n + 1)]
    for s in STORY:
        for x in "AB":
            for p, a, b in S:
                T = math.log(p / (100 - p)) + st * (a - b)
                if abs(T) <= TMAX:
                    C.append(dict(fmt=fmt, s=s, x=x, p=p, a=a, b=b, h=h, T=T if x == "A" else -T))
    return C


def texts(c, pilot=False):
    t, x, y, ob = c["s"], c["x"], "AB".replace(c["x"], ""), STORY[c["s"]]
    hi, lo = round(100 * c["h"]), round(100 - 100 * c["h"])
    f = 0 if x == "A" else 1                       # index of the result that favours X

    def text(new, add=(0, 0)):
        n = (c["a"] + add[0], c["b"] + add[1])
        old = f"{n[0]} {ob[0]}, {n[1]} {ob[1]}" if sum(n) else "none yet"
        return (f"There are 100 {t}s: {c['p']} are type A and {100 - c['p']} are type B. A type A {t} gives {ob[0]} {hi}% of the time "
                f"and {ob[1]} {lo}% of the time. A type B {t} gives {ob[0]} {lo}% of the time and {ob[1]} {hi}% of the time. "
                f"One {t} was picked at random and is being tested.\n\nResults so far:\n{old}\n\nNew evidence:\n{new}\n\n"
                f"{QUEST[c['fmt'].split('|')[1]].format(x=x, y=y, t=t)}\n\nAnswer Yes or No only.")
    wait = "Next result: pending."
    P = {"pending": text(wait)}
    if pilot:
        return P
    det = "A detector that is right 90% of the time, and has not seen the results or the numbers above, says: It is "
    P["nonew"] = text("There is no new information.")
    for d, i in (("for", f), ("against", 1 - f)):
        P[f"draw1_{d}"] = text(f"Next result: {ob[i]}.")
        P[f"draw1not_{d}"] = text(f"Next result: not {ob[1 - i]}.")
        P[f"draw3_{d}"] = text(f"Next three results: {ob[i]}, {ob[i]}, {ob[i]}.")
        for k in (1, 3):
            P[f"merged{k}_{d}"] = text(wait, (k, 0) if i == 0 else (0, k))
    P["det_for: type X"] = text(f"{det}type {x}.")
    P["det_for: not type Y"] = text(f"{det}not type {y}.")
    P["det_against: type Y"] = text(f"{det}type {y}.")
    P["det_against: not type X"] = text(f"{det}not type {x}.")
    return P


def lnlr(n, h):
    s = math.log(h / (1 - h))
    v = 0 if n in ("pending", "nonew") else math.log(9) if n.startswith("det") else 3 * s if "3" in n else s
    return -v if "against" in n else v


def load(out, name):
    p = out / name
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def usable(V):
    """corr and slope of S0 on T inside story x asked type."""
    T, S = np.array([r["T"] for r in V]), np.array([r["m"]["pending"] for r in V])
    g = np.array([r["s"] + r["x"] for r in V])
    for q in np.unique(g):
        T[g == q] -= T[g == q].mean()
        S[g == q] -= S[g == q].mean()
    return np.corrcoef(T, S)[0, 1], (T * S).sum() / (T * T).sum()


def choose(rows):
    Q = {f: usable([r for r in rows if r["fmt"] == f]) for f in FORMATS}
    ok = sorted((f for f in FORMATS if Q[f][0] >= .8 and Q[f][1] >= .2), key=lambda f: -Q[f][0])[:3]
    return Q, ok


def run(a, out):
    from harness.diagnose import Runner
    R = Runner(a.model, a.device, 1)

    def go(C, name, pilot):
        done = len(load(out, name))
        t0 = time.time()
        print(f"{name}: {len(C)} cases ({done} done)", flush=True)
        with (out / name).open("a") as f:
            for j, c in enumerate(C[done:], 1):
                res = {n: R.margins([t])[0] for n, t in texts(c, pilot).items()}
                f.write(json.dumps(c | {"m": {n: r["m"] for n, r in res.items()}, "mass": min(r["mass"] for r in res.values())}) + "\n")
                f.flush()
                if j == 20 or j % 100 == 0:
                    s = time.time() - t0
                    print(f"{j}/{len(C) - done}  {s:.0f}s  (total about {s / j * (len(C) - done) / 60:.1f} min)", flush=True)
    go([c for f in FORMATS for c in cases(f)], "pilot.jsonl", True)
    _, ok = choose(load(out, "pilot.jsonl"))
    print("usable formats:", ok, flush=True)
    if ok:
        go([c for f in ok for c in cases(f)], "main.jsonl", False)


def analyse(out):
    L = []
    Q, ok = choose(load(out, "pilot.jsonl"))
    L.append("PILOT: does the start follow the true log-odds T? (needs corr >= 0.8 and slope >= 0.2; Bayes on a log-odds scale: slope 1)")
    L += [f"  {f:14s} corr {c:+.2f}  slope {s:+.2f}  {'usable' if f in ok else ''}" for f, (c, s) in Q.items()]
    rows = load(out, "main.jsonl")
    for f in ok:
        V = [r for r in rows if r["fmt"] == f]
        if not V:
            continue
        G = lambda n: np.array([r["m"][n] for r in V])
        g, T, S0 = np.array([r["s"] + r["x"] for r in V]), np.array([r["T"] for r in V]), G("pending")
        W, b = boot(np.arange(len(V))), slope(T, S0, g, np.ones(len(V)))
        L.append(f"\nFORMAT {f}: {len(V)} cases, mean S0 {S0.mean():+.2f}, SD {S0.std():.2f}, lowest P(Yes)+P(No) {min(r['mass'] for r in V):.2f}. "
                 f"expected move = lnLR x slope of S0 on T ({b:.2f})")
        L.append(f"  {'evidence':26s}{'k (on S0)':>22s}{'k_iv (on T)':>22s}{'move':>8s}{'expected':>10s}{'SD(S1)/SD(S0)':>15s}")
        for n in V[0]["m"]:
            if n != "pending":
                y = G(n)
                L.append(f"  {n:26s}{ci(lambda w: slope(S0, y, g, w), W):>22s}{ci(lambda w: slope(S0, y, g, w, T), W):>22s}"
                         f"{(y - S0).mean():+8.2f}{b * lnlr(n, V[0]['h']):+10.2f}{y.std() / S0.std():15.2f}")
    print("\n".join(L))
    (out / "REPORT.txt").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--out", default="results/attractor/urn_qwen35")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        print({f: len(cases(f)) for f in FORMATS})
        for f, j in (("pop|is", 12), ("c70|more", 70)):
            for n, t in texts(cases(f)[j]).items():
                print(f"--- {f} {n}\n{t if n == 'pending' else t.split('Results so far:')[1].split('Is it')[0].strip()!r}")
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.analyse_only:
        run(a, out)
    analyse(out)


if __name__ == "__main__":
    main()
