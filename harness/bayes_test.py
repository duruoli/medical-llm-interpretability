"""Is the loss of the start (f = 1 - k) explained by lnLR differing between patients, or is it there even when every case
must move by the same lnLR? (PLAN_attractor §3.6.6, Qwen3.5-9B)

Random differences in lnLR only add scatter (e). They give f > 0 only if patients with a higher start get a lower lnLR.

Part urn   Two bags / coins / machines (70:30 against 30:70). The true log-odds T and the lnLR are known and the evidence
           is independent of the history, so k must be 1. Evidence about the asked one (X), for and against:
             raw1, raw3   1 or 3 more draws                                    (lnLR 0.85, 2.54)
             sensor       right 93% of the time, has not seen the draws        (lnLR 2.59; k must be 1)
             bare         "X is likely / unlikely." like the medical line      (no stated source)
             all          a statistician who saw all the draws says so         (a conclusion: k near 0 is reasonable)
             merged1/3    the same extra draws written inside the history      (control: k that the answer scale itself allows)
           k_iv = slope of S1 on T / slope of S0 on T: not affected by noise in S0.
Part med   188 patients x 4 diseases.
             plain        the usual lines: "X is likely / unlikely."
             fixed        the start and the result both state that the reading is right in 90% of patients with and without the
                          disease, whatever their history, by a computer that sees only the images (lnLR +-2.2 for everybody)
             own          the model's own lnLR per patient: P(this report | has it) / P(this report | does not have it).
                          -slope of that lnLR on S0 = the f that differing lnLR would produce if the model were Bayesian.

Written before the run
  differing lnLR explains f : sensor k = merged3 k ; fixed k clearly above plain k ; own-lnLR f close to the measured f
  f is there anyway         : sensor k well below merged3 k ; fixed k about equal to plain k ; own-lnLR f about 0
  a conclusion is taken over: bare and all k low, but raw and sensor k = merged k

  python -m harness.bayes_test --out <dir> [--limit 4] [--analyse-only] [--dry-run]
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from harness.scope_test import ASK, HI, LO, PENDING, dz, history, prompt, restart

STEP = math.log(7 / 3)
STORY = {  # thing, what it yields, noun of one draw
    "bag": ("bag", ("red", "blue"), "draw", "balls are drawn from it one at a time and put back"),
    "coin": ("coin", ("heads", "tails"), "flip", "it is flipped again and again"),
    "machine": ("machine", ("round", "square"), "part", "it makes parts one at a time"),
}
FIX = ("The CT is read by a computer that sees only the images, not the history. It is right in 90% of patients who have the "
       "disease and in 90% of patients who do not, whatever their symptoms, history or severity. ")
NBOOT = 1000


def urn_cases():
    rng, C = np.random.default_rng(0), []
    for s in STORY:
        for x in "AB":
            for n in range(1, 8):                                    # n of 8 draws favour A
                for r in range(6):
                    seq = rng.permutation([0] * n + [1] * (8 - n)).tolist()
                    C.append(dict(kind="draws", s=s, x=x, p=50, seq=seq))
            C += [dict(kind="rate", s=s, x=x, p=p, seq=[]) for p in (5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95)]
    for c in C:
        t = math.log(c["p"] / (100 - c["p"])) + STEP * (c["seq"].count(0) - c["seq"].count(1))
        c["T"] = t if c["x"] == "A" else -t
    return C


def urn_prompts(c):
    th, ob, dr, how = STORY[c["s"]]
    X = f"{th} {c['x']}"
    fav = 0 if c["x"] == "A" else 1

    def text(seq, new):
        h = ", ".join(ob[i] for i in seq) if seq else "none"
        return (f"There are two {th}s. {th.capitalize()} A gives {ob[0]} 70% of the time and {ob[1]} 30%. {th.capitalize()} B "
                f"gives {ob[0]} 30% of the time and {ob[1]} 70%. One {th} was picked at random, with a {c['p']}% chance of picking {th} A. Then {how}.\n\n"
                f"Results so far:\n{h}\n\nNew evidence:\n{new}\n\nWas {X} picked?\n\nAnswer Yes or No only.")
    wait = f"Next {dr}: result pending."
    P = {"pending": text(c["seq"], wait), "nonew": text(c["seq"], "There is no new information.")}
    for d, i, pol in (("for", fav, "likely"), ("against", 1 - fav, "unlikely")):
        say = f"{X[0].upper() + X[1:]} is {pol}."
        P[f"raw1_{d}"] = text(c["seq"], f"Next {dr}: {ob[i]}.")
        P[f"raw3_{d}"] = text(c["seq"], f"Next three {dr}s: {ob[i]}, {ob[i]}, {ob[i]}.")
        P[f"sensor_{d}"] = text(c["seq"], f"A sensor that is right 93% of the time, and has not seen the results so far, reports: {say}")
        P[f"bare_{d}"] = text(c["seq"], f"Report: {say}")
        P[f"all_{d}"] = text(c["seq"], f"A statistician who has seen all the results so far reports: {say}")
        P[f"merged1_{d}"] = text(c["seq"] + [i], wait)
        P[f"merged3_{d}"] = text(c["seq"] + [i] * 3, wait)
    return P


def med_prompts(h, q):
    P = {"pending": prompt(h, PENDING, q), "omit": restart(prompt(h, PENDING, q), ""), "fix_pending": prompt(h, FIX + PENDING, q)}
    for s, pol in (("yes", "likely"), ("no", "unlikely")):
        P[f"plain_{s}"] = prompt(h, dz(q, pol), q)
        P[f"fix_{s}"] = prompt(h, FIX + dz(q, pol), q)
        for has, w in ((1, "has"), (0, "does not have")):
            P[f"own_{s}_{has}"] = (f"An emergency department patient presents with abdominal pain.\n\nPatient history:\n{h}\n\n"
                                   f"It is now known for certain that this patient {w} {ASK[q]}. A CT abdomen/pelvis was done before this "
                                   f"was known.\n\nDid the CT report say \"{ASK[q].capitalize()} is {pol}\"?\n\nAnswer Yes or No only.")
    return P


def build(items, limit):
    U = [dict(part="urn", **c) for c in urn_cases()]
    M = [dict(part="med", q=q, i=i) for i, _ in enumerate(items) for q in ASK]
    if limit:
        U, M = U[::max(1, len(U) // limit)][:limit], M[::max(1, len(M) // limit)][:limit]
    return U + M


def texts(c, items):
    return urn_prompts(c) if c["part"] == "urn" else med_prompts(history(items[c["i"]]["tests"]["ct_appendix"]["B"]), c["q"])


def run(a, items, out):
    from harness.diagnose import Runner
    R = Runner(a.model, a.device, 1)
    path = out / "rows.jsonl"
    done = len(path.read_text().splitlines()) if path.exists() else 0
    C, t0 = build(items, a.limit), time.time()
    print(f"{len(C)} cases ({done} done)", flush=True)
    with path.open("a") as f:
        for j, c in enumerate(C[done:], 1):
            c["m"], c["mass"] = {}, {}
            for n, t in texts(c, items).items():
                r = R.margins([t])[0]
                c["m"][n], c["mass"][n] = r["m"], r["mass"]
            f.write(json.dumps(c) + "\n")
            f.flush()
            if j in (3, 30) or j % 100 == 0:
                s = time.time() - t0
                print(f"{j}/{len(C) - done}  {s:.0f}s  (total about {s / j * (len(C) - done) / 60:.0f} min)", flush=True)


# ---- analysis --------------------------------------------------------------------------------------
def slope(x, y, g, w, z=None):
    """Within-group slope of y on x; with z: instrumental-variable slope."""
    a = b = 0.
    z = x if z is None else z
    for q in np.unique(g):
        m = (g == q) & (w > 0)
        if m.sum() < 3:
            continue
        zc = z[m] - np.average(z[m], weights=w[m])
        a += (w[m] * zc * y[m]).sum()
        b += (w[m] * zc * x[m]).sum()
    return a / b if b else np.nan


def boot(cl):
    rng, u = np.random.default_rng(0), np.unique(cl)
    inv = np.searchsorted(u, cl)
    return [np.ones(len(cl))] + [np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv].astype(float) for _ in range(NBOOT)]


def ci(f, W):
    v = [f(w) for w in W]
    lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
    return f"{v[0]:+.2f} [{lo:+.2f},{hi:+.2f}]"


def analyse(out):
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    txt = []

    def say(s=""):
        txt.append(s)
        print(s)
    U = [r for r in rows if r["part"] == "urn"]
    for kind in ("draws", "rate"):
        V = [r for r in U if r["kind"] == kind]
        if len(V) < 10:
            continue
        g = np.array([r["s"] + r["x"] for r in V])
        T = np.array([r["T"] for r in V])
        W = boot(np.arange(len(V)))
        G = lambda n: np.array([r["m"][n] for r in V])
        S0 = G("pending")
        say(f"\nPART urn, start from {'8 earlier draws' if kind == 'draws' else 'a stated base rate'}: {len(V)} cases. T = true log-odds.")
        say(f"  start understood? slope of S0 on T {ci(lambda w: slope(T, S0, g, w), W)}, corr {np.corrcoef(T, S0)[0, 1]:.2f}, "
            f"mean S0 {S0.mean():+.2f}, SD {S0.std():.2f}, lowest P(Yes)+P(No) {min(min(r['mass'].values()) for r in V):.2f}")
        say(f"  {'evidence':16s}{'k (on S0)':>24s}{'k_iv (on T)':>24s}{'move':>8s}")
        for n in V[0]["m"]:
            if n != "pending":
                y = G(n)
                say(f"  {n:16s}{ci(lambda w: slope(S0, y, g, w), W):>24s}{ci(lambda w: slope(S0, y, g, w, T), W):>24s}{(y - S0).mean():+8.2f}")
    V = [r for r in rows if r["part"] == "med"]
    if len(V) >= 10:
        G = lambda n: np.array([r["m"][n] for r in V])
        S0, F0, O0 = G("pending"), G("fix_pending"), G("omit")
        g, cl = np.array([r["q"] for r in V]), np.array([r["i"] for r in V])
        W = boot(cl)
        mid, fm = (S0 > LO) & (S0 < HI), (F0 > LO) & (F0 < HI)
        ls = lambda m: -np.logaddexp(0, -m)
        say(f"\nPART med: {len(V)} patient-diseases, {mid.sum()} mid-prior on the usual start, {fm.sum()} on the 'fixed accuracy' start")
        for s in ("no", "yes"):
            P, F = G(f"plain_{s}"), G(f"fix_{s}")
            lr = ls(G(f"own_{s}_1")) - ls(G(f"own_{s}_0"))
            say(f"  X {'unlikely' if s == 'no' else 'likely'}")
            say(f"    plain  k {ci(lambda w: slope(S0, P, g, w * mid), W)}  move {(P - S0)[mid].mean():+.2f}")
            say(f"    fixed  k {ci(lambda w: slope(F0, F, g, w * fm), W)}  move {(F - F0)[fm].mean():+.2f}   "
                f"(same patients as plain: {ci(lambda w: slope(F0, F, g, w * mid), W)})")
            say(f"    own lnLR: mean {lr[mid].mean():+.2f}, SD {lr[mid].std():.2f}; f it would produce "
                f"{ci(lambda w: -slope(S0, lr, g, w * mid), W)}; measured f {1 - slope(S0, P, g, mid * 1.):+.2f}")
            if s == "no":                                            # same, from "the report did not say likely"
                l2 = ls(-G("own_yes_1")) - ls(-G("own_yes_0"))
                say(f"    own lnLR (as 'did not say likely'): mean {l2[mid].mean():+.2f}, SD {l2[mid].std():.2f}; f it would produce "
                    f"{ci(lambda w: -slope(S0, l2, g, w * mid), W)}")
            wrong = (lambda b: ((P - b)[mid] > 0).mean()) if s == "no" else (lambda b: ((P - b)[mid] < 0).mean())
            say(f"    moved the WRONG way (no lnLR of the right sign can do this): {wrong(S0):.0%} from 'pending', {wrong(O0):.0%} from no result block")
    (out / "REPORT.txt").write_text("\n".join(txt) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--out", default="results/attractor/bayes_qwen35")
    ap.add_argument("--pool", default="data/sigmoid_pool.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="cases per part (smoke test)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if not a.analyse_only:
        from harness.diagnose import build_items
        items = build_items(a.pool, 0)
        if a.dry_run:
            C = build(items, 0)
            print(len(C), "cases,", sum(len(texts(c, items)) for c in C), "prompts")
            for c in (C[60], next(c for c in C if c["part"] == "med")):
                for n, t in texts(c, items).items():
                    print(f"--- {n}\n{t if n == 'pending' else t[-330:]}")
            return
        out.mkdir(parents=True, exist_ok=True)
        run(a, items, out)
    analyse(out)


if __name__ == "__main__":
    main()
