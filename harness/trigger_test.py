"""Qwen3.5-9B: what makes the start change its code, the disease NAME in the result line or its VERDICT? And is the patient
already judged at the result line? (PLAN_attractor §3.6.3, follow-up of name_test.py)

Part trigger  12 result lines x 4 asked diseases x all patients. k = slope of the answer on S0 (1 = start kept). Probes on the
              residual stream at the question's disease name, </think> and the last token: old = reader trained on pending
              prompts, any = reader trained on that line itself.
Part judge    residual stream of ANOTHER patient on the tokens of the RESULT LINE (same question, same line), after layer L.
              The answer is regressed on both starts. "source" > 0 = patient information that decides the answer passes there.
              Controls: the same swap in a line about another disease, and in the pending line.

Written before the run
  trigger  name is enough    : name_pend / name_ordered lose the old code like own_no
           content is enough : organ_normal / organ_abnormal lose it, name_pend does not
           both needed       : only own_no / own_yes (and the reversed wordings) lose it
  judge    guess J (the patient is judged at the result's disease name, the question fetches that judgement):
           own_yes, result name, layers 9-13: source clearly > 0 and larger than in the controls. About 0 = J is not supported.

  python -m harness.trigger_test --margins margins.json --out out --parts trigger
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from harness.origin_test import line_text, pick
from harness.scope_test import ASK, CT, HI, LO, PENDING, history, kfit, prompt, ridge_cv

ORGAN = {"appendicitis": ("appendix", "The appendix is enlarged and inflamed."),
         "diverticulitis": ("sigmoid colon", "The sigmoid colon is thickened and inflamed."),
         "cholecystitis": ("gallbladder", "The gallbladder is thickened and inflamed."),
         "pancreatitis": ("pancreas", "The pancreas is swollen and inflamed.")}
XLAY, XPOS = (7, 9, 10, 11, 12, 13, 15, 17), ("question name", "</think>", "last")
PLAY = (7, 9, 11, 13, 15)
JLINES = ("own_yes", "own_no", "other_no", "pending")
JGROUPS = ("result name", "result rest", "whole result", "question name", "all from result on")
NBOOT = 1000


def trig_lines(q):
    n, (o, abn) = ASK[q], ORGAN[q]
    return {"pending": PENDING,
            "name_pend": f"{CT} for {n}: result pending.",                   # name, no verdict
            "name_ordered": f"{CT} was ordered to evaluate for {n}.",        # name, no verdict
            "organ_normal": f"{CT} impression: The {o} is normal.",          # verdict, no name
            "organ_abnormal": f"{CT} impression: {abn}",                     # verdict, no name
            "kidney_normal": f"{CT} impression: The left kidney is normal.",  # verdict on something else
            "other_no": line_text(q, "other_no"),                            # name + verdict, another disease
            "own_no": line_text(q, "own_no"),                                # name, then verdict
            "own_yes": line_text(q, "own_yes"),
            "rev_no": f"{CT} impression: Unlikely to be {n}.",               # verdict, then name
            "rev_yes": f"{CT} impression: Likely to be {n}.",
            "bare_name": f"{CT} impression: {n[0].upper() + n[1:]}."}        # name only, reads as an affirmation


def run(a, items, out):
    import torch
    from harness.diagnose import Runner
    R = Runner(a.model, a.device, 1)
    M = json.loads(Path(a.margins).read_text())
    st = {"n": 0, "save": None, "put": {}}

    def hook(L):
        def f(m, args, o):
            h = o[0] if isinstance(o, tuple) else o
            if st["save"] is not None:
                st["save"][L] = h[0, -st["n"]:].clone()
            if L not in st["put"]:
                return None
            ix, d = st["put"][L]
            h = h.clone()
            h[0, -st["n"]:][ix] = d[ix]                  # a view: writing changes h
            return (h, *o[1:]) if isinstance(o, tuple) else h
        return f
    for n, m in R.hf.named_modules():
        if "visual" not in n and (g := re.fullmatch(r".*\.layers\.(\d+)", n)):
            m.register_forward_hook(hook(int(g[1])))

    def tokens(text, q):
        """Groups of token positions, counted from the start of the result line."""
        full = R.chat(text)
        enc = R.tok(full, add_special_tokens=False, return_offsets_mapping=True)
        r0 = full.rindex("New test result:\n") + len("New test result:\n")
        r1 = full.index("\n\nDoes this patient have", r0)
        off = [(u, v) for u, v in enc.offset_mapping if v > r0]
        at = lambda u0, u1: [k for k, (u, v) in enumerate(off) if v > u0 and u < u1]      # noqa: E731
        n0 = full.index(ASK[q], r1)
        G = {"whole result": at(r0, r1), "question name": at(n0, n0 + len(ASK[q])), "all from result on": list(range(len(off)))}
        line = full[r0:r1]
        if " is " in line and "impression: " in line:
            u = r0 + line.index("impression: ") + len("impression: ")
            G["result name"] = at(u, r0 + line.index(" is "))
            G["result rest"] = [k for k in G["whole result"] if k not in G["result name"]]
        ids = enc.input_ids[-len(off):]
        return len(off), G, ids

    def forward(text, n, save=False, put=None):
        st.update(n=n, save={} if save else None, put=put or {})
        m = R.margins([text])[0]["m"]
        s, st["save"], st["put"] = st["save"], None, {}
        return m, s

    def timed(rows, f, name):
        t0 = time.time()
        for c, r in enumerate(rows, 1):
            f(*r)
            if c in (1, 5) or c % 50 == 0:
                s = time.time() - t0
                print(f"{name} {c}/{len(rows)}  {s:.0f}s  (total about {s / c * len(rows) / 60:.0f} min)", flush=True)
    hist = lambda i: history(items[i]["tests"]["ct_appendix"]["B"])      # noqa: E731

    if "trigger" in a.parts:
        names = list(trig_lines("appendicitis"))
        N = a.limit or len(items)
        Y = {f"{q}|{x}": [None] * len(items) for q in ASK for x in names}
        X = {(q, x): np.zeros((len(items), len(XLAY), len(XPOS), R.cfg.hidden_size), np.float16) for q in ASK for x in names}

        def one(q, i):
            for x, l in trig_lines(q).items():
                t = prompt(hist(i), l, q)
                n, G, _ = tokens(t, q)
                m, S = forward(t, n, save=True)
                Y[f"{q}|{x}"][i] = m
                X[q, x][i] = torch.stack([S[L][[G["question name"][-1], n - 2, n - 1]] for L in XLAY]).float().cpu().numpy()
        timed([(q, i) for i in range(N) for q in ASK], one, "trigger")
        (out / "trigger.json").write_text(json.dumps(Y))
        (out / "states").mkdir(exist_ok=True)
        for (q, x), v in X.items():
            np.save(out / "states" / f"{q}__{x}.npy", v)

    if "judge" in a.parts:
        obs = pick(M, a.per)
        rng, src = np.random.default_rng(0), {}
        for q in ASK:
            v = [i for k, i in obs if k == q]
            p = rng.permutation(len(v))
            src |= {(q, v[p[j]]): v[p[(j + 1) % len(v)]] for j in range(len(v))}      # one cycle: never the patient itself
        if a.limit:
            obs = obs[::max(1, len(obs) // a.limit)][:a.limit]
        fh = (out / "judge.jsonl").open("w")

        def one(q, i):
            row = {"q": q, "i": i, "src": src[q, i], "base": {}, "swap": {}}
            for x in JLINES:
                l = line_text(q, x)
                t, t2 = prompt(hist(i), l, q), prompt(hist(src[q, i]), l, q)
                (n, G, ids), (n2, _, ids2) = tokens(t, q), tokens(t2, q)
                assert ids == ids2, "tokens from the result line on differ between patients"
                D = forward(t2, n2, save=True)[1]
                row["base"][x] = forward(t, n)[0]
                for L in PLAY:
                    for g in JGROUPS:
                        if g in G:
                            row["swap"][f"{x}|{L}|{g}"] = forward(t, n, put={L: (torch.tensor(G[g], device=R.device), D[L])})[0]
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        timed(obs, one, "judge")


# ---- analysis --------------------------------------------------------------------------------------
def analyse(out, margins):
    M = json.loads(Path(margins).read_text())
    txt = []

    def say(s=""):
        txt.append(s)
        print(s, flush=True)

    if (out / "trigger.json").exists():
        Y = {k: np.array(v, float) for k, v in json.loads((out / "trigger.json").read_text()).items()}
        names = list(trig_lines("appendicitis"))
        n, rng = len(Y["appendicitis|pending"]), np.random.default_rng(0)
        W = [np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(NBOOT)]
        g, pid = np.repeat(np.arange(len(ASK)), n), np.tile(np.arange(n), len(ASK))
        x = np.concatenate([Y[f"{q}|pending"] for q in ASK])
        m = (x > LO) & (x < HI)
        say(f"PART trigger: k = share of the start kept, mid-prior patients ({m.sum()} obs); move = mean answer - mean S0.")
        for l in names:
            y = np.concatenate([Y[f"{q}|{l}"] for q in ASK])
            k = [kfit(x[m], y[m], g[m], w[pid[m]]) for w in W]
            lo, hi = np.nanpercentile(k[1:], [2.5, 97.5])
            say(f"  {l:15s}{k[0]:+.2f} [{lo:+.2f},{hi:+.2f}]  move {(y - x)[m].mean():+.2f}   {trig_lines('appendicitis')[l]}")
        if (out / "states").exists():
            folds = np.random.default_rng(1).permutation(n) % 5
            F = {(q, l): np.load(out / "states" / f"{q}__{l}.npy").astype(np.float32) for q in ASK for l in names}
            say("\nProbe, any / old (median over the asked diseases). any = correlation with S0, reader trained on that line;"
                "\nold = slope of the reader trained on pending prompts, relative to pending (1 = old code intact).")
            for b, p in enumerate(XPOS):
                say(f" {p}\n  {'line':15s}" + "".join(f"{'L' + str(L):>14s}" for L in XLAY))
                tab = {l: [] for l in names}
                for a in range(len(XLAY)):
                    c = {l: [] for l in names}
                    for q in ASK:
                        xq = Y[f"{q}|pending"]
                        mq, o, Xb = (xq > LO) & (xq < HI), np.ones(n), F[q, "pending"][:, a, b]
                        p0 = ridge_cv(Xb, xq, Xb, folds)
                        s0 = kfit(xq[mq], p0[mq], o[mq], o[mq])
                        for l in names:
                            X = F[q, l][:, a, b]
                            c[l].append((np.corrcoef(xq[mq], ridge_cv(X, xq, X, folds)[mq])[0, 1],
                                         kfit(xq[mq], ridge_cv(Xb, xq, X, folds)[mq], o[mq], o[mq]) / s0))
                    for l in names:
                        tab[l].append("%+.2f/%+.2f" % tuple(np.median(c[l], 0)))
                for l in names:
                    say(f"  {l:15s}" + "".join(f"{v:>14s}" for v in tab[l]))

    if (out / "judge.jsonl").exists():
        rows = [json.loads(v) for v in (out / "judge.jsonl").read_text().splitlines()]
        S0 = {q: np.array(M[f"cross|{q}|pending"], float) for q in ASK}
        g, pid = np.array([r["q"] for r in rows]), np.array([r["i"] for r in rows])
        own, so = (np.array([S0[r["q"]][r[k]] for r in rows]) for k in ("i", "src"))
        rng, pats = np.random.default_rng(0), np.unique(pid)
        W = [np.ones(len(rows))] + [np.bincount(rng.choice(pats, len(pats)), minlength=pid.max() + 1)[pid].astype(float) for _ in range(300)]

        def fit(y, w):
            A, z = np.stack([own, so], 1).astype(float), y.astype(float).copy()
            for q in np.unique(g):
                k = g == q
                if w[k].sum():
                    A[k] -= np.average(A[k], axis=0, weights=w[k])
                    z[k] -= np.average(z[k], weights=w[k])
            return np.linalg.lstsq(A.T @ (A * w[:, None]), A.T @ (z * w), rcond=None)[0]
        say(f"\nPART judge ({len(rows)} cases): the answer follows own / source start [95% CI of source] after swapping in another patient.")
        for x in JLINES:
            b = fit(np.array([r["base"][x] for r in rows]), W[0])
            say(f" line {x}: no swap {b[0]:+.2f} / {b[1]:+.2f}")
            gs = [c for c in JGROUPS if f"{x}|{PLAY[0]}|{c}" in rows[0]["swap"]]
            say(f"  {'L':>3s}" + "".join(f"{c:>30s}" for c in gs))
            for L in PLAY:
                c = []
                for s in gs:
                    B = np.array([fit(np.array([r["swap"][f"{x}|{L}|{s}"] for r in rows]), w) for w in W])
                    c.append(f"{B[0, 0]:+.2f} / {B[0, 1]:+.2f} [{np.percentile(B[1:, 1], 2.5):+.2f},{np.percentile(B[1:, 1], 97.5):+.2f}]")
                say(f"  {L:3d}" + "".join(f"{v:>30s}" for v in c))
    (out / "REPORT.txt").write_text("\n".join(txt) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--margins", default="results/attractor/scope_qwen35/margins.json")
    ap.add_argument("--out", default="results/attractor/trigger_qwen35")
    ap.add_argument("--pool", default="data/sigmoid_pool.jsonl")
    ap.add_argument("--parts", nargs="+", default=["trigger", "judge"])
    ap.add_argument("--per", type=int, default=25, help="patients per asked disease (judge)")
    ap.add_argument("--limit", type=int, default=0, help="cases (smoke test)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--run-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.analyse_only:
        from harness.diagnose import build_items
        run(a, build_items(a.pool, 0), out)
    if not a.run_only:
        analyse(out, a.margins)


if __name__ == "__main__":
    main()
