"""Medical question with a STATED start: is the start lost because it was inferred from the history, or because of the result's wording?
(PLAN_attractor §3.6.7, Qwen3.5-9B; follows box_test, where a stated start survived and "unlikely" kept least.)

"Based on this history, the emergency physician estimates a 30% chance of acute appendicitis." p is drawn at random for each case, so
it is unrelated to the patient. T = logit(p) ; H = the model's own start from the history alone (usual "result pending" margin).
Pilot (added after a 40-case trial in which the answer ignored the estimate, slope 0.10): 2 ways of stating the number x 2 questions,
       judged on the pending answers only; the one with the largest a is used, and nothing is run if a < 0.2.
Sets   plain  history only            both  history + stated number            number  one-line history + stated number
Lines  verdict "X is likely / unlikely."   posneg "CT for X: positive / negative."   found "X found. / No X found."
Pending answer = a T + b H ; answer after the result = a' T + b' H.   k_num = a'/a, k_hist = b'/b  (1 = kept).
Scale control (set number): shift T by one amount for everybody until the mean equals the mean after the result, read the answer off the
model's own pending curve: the k a constant lnLR would give on this answer scale.

Written before the run
  valid only if  a >= 0.2, and the two results of a wording differ by more than 1.5 on average
  inferred start is what gets lost : after "unlikely" k_num >= 0.5 and clearly above k_hist
  the wording does it              : k_num and k_hist both low after "unlikely", clearly higher after "negative"
  any result does it               : k_num and k_hist low for all wordings

  python -m harness.prior_test --out <dir> [--limit 8] [--analyse-only] [--dry-run]
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from harness.bayes_test import boot, ci, slope
from harness.scope_test import ASK, CT, HI, LO, PENDING, dz, history, prompt

PS = (1, 2, 5, 10, 20, 30, 50, 70, 80, 90, 95, 98, 99)
WHO = ("24-year-old man", "31-year-old woman", "45-year-old man", "58-year-old woman", "70-year-old man")
SAY = {"est": "Based on this history, the emergency physician estimates a {p}% chance of {d}.",
       "freq": "Of 100 earlier patients with the same history as this one, {p} had {d} and {r} did not."}
ASKS = {"is": "Does this patient have ", "probably": "Does this patient probably have "}
FMTS = [f"{s}|{k}" for s in SAY for k in ASKS]
WORDS = ("verdict", "posneg", "found")


def result_lines(q):
    d = ASK[q]
    return {"pending": PENDING, "verdict_yes": dz(q, "likely"), "verdict_no": dz(q, "unlikely"),
            "posneg_yes": f"{CT} for {d}: positive.", "posneg_no": f"{CT} for {d}: negative.",
            "found_yes": f"{CT} impression: {d.capitalize()} found.", "found_no": f"{CT} impression: No {d} found."}


def texts(c, items, fmt, pilot=False):
    s, k = fmt.split("|")
    P = {n: t.replace(ASKS["is"], ASKS[k]) for n, t in raw_texts(c, items, SAY[s].format(p=c["p"], r=100 - c["p"], d=ASK[c["q"]])).items()}
    return {n: t for n, t in P.items() if n.endswith("pending")} if pilot else P


def raw_texts(c, items, say):
    q = c["q"]
    if c["set"] == "number":
        return {n: prompt(f"{WHO[c['i']]} with abdominal pain. {say}", r, q) for n, r in result_lines(q).items()}
    h = history(items[c["i"]]["tests"]["ct_appendix"]["B"]).rstrip()
    return {f"{s}:{n}": prompt(hh, r, q) for s, hh in (("plain", h), ("both", f"{h} {say}")) for n, r in result_lines(q).items()}


def cases(items, limit):
    rng = np.random.default_rng(0)
    N = [dict(set="number", q=q, i=w, p=p) for q in ASK for w in range(len(WHO)) for p in PS]
    B = [dict(set="both", q=q, i=i, p=int(rng.choice(PS))) for i in range(0, len(items), 2) for q in ASK]
    if limit:
        N, B = N[::len(N) // limit][:limit], B[::len(B) // limit][:limit]
    return N + B


def fit2(V, n="both:pending"):
    """a, b of the pending answer = a T + b H inside each disease, mid-prior cases."""
    T = np.array([math.log(r["p"] / (100 - r["p"])) for r in V])
    H, Y = np.array([r["m"]["plain:pending"] for r in V]), np.array([r["m"][n] for r in V])
    g, m = np.array([r["q"] for r in V]), (H > LO) & (H < HI)
    X = np.stack([T, H], 1)[m]
    Y, g = Y[m], g[m]
    for q in np.unique(g):
        X[g == q] -= X[g == q].mean(0)
        Y[g == q] -= Y[g == q].mean()
    return np.linalg.lstsq(X, Y, rcond=None)[0], int(m.sum())


def choose(out):
    R = [json.loads(x) for x in (out / "pilot.jsonl").read_text().splitlines()]
    Q = {f: fit2([r for r in R if r["fmt"] == f]) for f in FMTS}
    best = max(Q, key=lambda f: Q[f][0][0])
    return Q, best if Q[best][0][0] >= .2 else None


def analyse(out):
    Q, best = choose(out)
    print("PILOT, pending answer = a T + b H: " + "; ".join(f"{f} a {c[0]:.2f} b {c[1]:.2f} (n {n})" for f, (c, n) in Q.items()) + f" -> {best}")
    if best is None or not (out / "rows.jsonl").exists():
        return
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    L, lg = [], lambda V: np.array([math.log(r["p"] / (100 - r["p"])) for r in V])
    V = [r for r in rows if r["set"] == "both"]
    G = lambda n: np.array([r["m"][n] for r in V])
    H, T, g, W = G("plain:pending"), lg(V), np.array([r["q"] for r in V]), boot(np.array([r["i"] for r in V]))
    mid = (H > LO) & (H < HI)

    def coef(y, w):
        """Weighted regression on T and H inside each disease."""
        X, Y, w = np.stack([T, H], 1).copy(), y.copy(), w * mid
        for q in np.unique(g):
            m = g == q
            if w[m].sum():
                X[m] -= np.average(X[m], axis=0, weights=w[m])
                Y[m] -= np.average(Y[m], weights=w[m])
        return np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * Y))
    P = G("both:pending")
    a, b = coef(P, W[0])
    L.append(f"SET both (history + stated number): {mid.sum()} of {len(V)} cases mid-prior on the history alone; corr(T, H) {np.corrcoef(T[mid], H[mid])[0, 1]:+.2f}")
    L.append(f"  pending answer = {a:.2f} T + {b:.2f} H -> {'VALID' if a >= .2 else 'NOT valid'} start; mean {P[mid].mean():+.2f}, SD {P[mid].std():.2f}")
    L.append(f"  {'result':14s}{'k_num':>22s}{'k_hist':>22s}{'move':>7s} | {'history only: k':>22s}{'move':>7s} | yes-no both, history only")
    for wd in WORDS:
        for s in ("no", "yes"):
            n = f"{wd}_{s}"
            y, z = G(f"both:{n}"), G(f"plain:{n}")
            dif = [(G(f"{t}:{wd}_yes") - G(f"{t}:{wd}_no"))[mid].mean() for t in ("both", "plain")]
            L.append(f"  {n:14s}{ci(lambda w: coef(y, w)[0] / coef(P, w)[0], W):>22s}{ci(lambda w: coef(y, w)[1] / coef(P, w)[1], W):>22s}"
                     f"{(y - P)[mid].mean():+7.2f} | {ci(lambda w: slope(H, z, g, w * mid), W):>22s}{(z - H)[mid].mean():+7.2f} | {dif[0]:+.2f}, {dif[1]:+.2f}")
    V = [r for r in rows if r["set"] == "number"]
    G = lambda n: np.array([r["m"][n] for r in V])
    S, T, g, W = G("pending"), lg(V), np.array([r["q"] for r in V]), boot(np.arange(len(V)))
    grid = np.array(sorted(set(T)))
    curve = {q: np.array([S[(g == q) & (T == t)].mean() for t in grid]) if all(((g == q) & (T == t)).any() for t in grid) else None for q in np.unique(g)}
    L.append(f"\nSET number (one-line history): {len(V)} cases; slope of pending on T {slope(T, S, g, W[0]):.2f}, mean {S.mean():+.2f}, SD {S.std():.2f}")
    L.append(f"  pending by stated %: " + "  ".join(f"{p}: {S[np.isclose(T, t)].mean():+.1f}" for p, t in zip(PS, grid)))
    L.append(f"  {'result':14s}{'k (on S0)':>22s}{'k_iv (on T)':>22s}{'move':>7s} | NOT USABLE, clipped at 1-99%: k with a constant lnLR (the lnLR used)")
    for wd in WORDS:
        for s in ("no", "yes"):
            y = G(f"{wd}_{s}")
            e, ds = np.full(len(V), np.nan), []
            for q, cv in curve.items():
                if cv is None:
                    continue
                m = g == q
                D = np.linspace(-9, 9, 181)
                fit = [np.interp(T[m] + d, grid, cv).mean() for d in D]
                d = D[int(np.argmin(np.abs(np.array(fit) - y[m].mean())))]
                ds.append(d)
                e[m] = np.interp(T[m] + d, grid, cv)
            ex = f"{slope(S, e, g, W[0]):+.2f} ({np.mean(ds):+.1f})" if ds and not np.isnan(e).any() else "n/a"
            L.append(f"  {wd + '_' + s:14s}{ci(lambda w: slope(S, y, g, w), W):>22s}{ci(lambda w: slope(S, y, g, w, T), W):>22s}{(y - S).mean():+7.2f} | {ex}")
    L.insert(0, "PILOT, pending answer = a T + b H: " + "; ".join(f"{f} a {c[0]:.2f} b {c[1]:.2f}" for f, (c, n) in Q.items()) + f" -> {best}")
    print("\n".join(L))
    (out / "REPORT.txt").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--out", default="results/attractor/prior_qwen35")
    ap.add_argument("--pool", default="data/sigmoid_pool.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="cases per set (smoke test)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if not a.analyse_only:
        from harness.diagnose import build_items
        items = build_items(a.pool, 0)
        C = cases(items, a.limit)
        if a.dry_run:
            print(len(C), "cases,", sum(len(texts(c, items, FMTS[0])) for c in C), "prompts")
            for c in (C[5], C[-3]):
                for n, t in texts(c, items, "freq|probably").items():
                    print(f"--- {n}\n{t[-420:]}" if n.endswith("pending") else f"--- {n}: {t.split('New test result:')[1].split(chr(10))[1]}")
            return
        out.mkdir(parents=True, exist_ok=True)
        from harness.diagnose import Runner
        R, path, t0 = Runner(a.model, a.device, 1), out / "rows.jsonl", time.time()
        if not (out / "pilot.jsonl").exists():
            with (out / "pilot.jsonl").open("w") as f:
                for c in (c for c in C if c["set"] == "both"):
                    for fmt in FMTS:
                        f.write(json.dumps(c | {"fmt": fmt, "m": {n: R.margins([t])[0]["m"] for n, t in texts(c, items, fmt, True).items()}}) + "\n")
        _, best = choose(out)
        print("format:", best, f"{time.time() - t0:.0f}s", flush=True)
        if best is None:
            return analyse(out)
        done = len(path.read_text().splitlines()) if path.exists() else 0
        with path.open("a") as f:
            for j, c in enumerate(C[done:], 1):
                f.write(json.dumps(c | {"m": {n: R.margins([t])[0]["m"] for n, t in texts(c, items, best).items()}}) + "\n")
                f.flush()
                if j == 20 or j % 100 == 0:
                    print(f"{j}/{len(C) - done}  {time.time() - t0:.0f}s", flush=True)
    analyse(out)


if __name__ == "__main__":
    main()
