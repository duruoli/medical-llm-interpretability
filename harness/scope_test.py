"""What triggers the loss of the start in Qwen3.5-9B: a denial of THE ASKED disease, or any denial? (PLAN_attractor §3.6)

Every result line is a one-word minimal pair, "... is likely." / "... is unlikely.", so only polarity and topic change.
Prompt order: history -> result -> question. S0 = margin with "result pending"; S1 = margin with the line; k = slope of
S1 on S0 over patients (1 = start kept, 0 = start lost).

Part cross   4 asked diseases x lines about: the asked disease (own), each of the other three (other), a kidney stone,
             an aortic aneurysm, a wrist fracture, a parking delay; plus two-sentence mixes. Hidden states saved.
Part levels  one sentence added to the history moves the start (ruled out / suspected / confirmed earlier), then
             likely / unlikely: is a denial special when the model was already sure?
Part starts  the usual 7 tests, start measured with 4 placeholder versions (is m an artefact of "pending"?).

Predictions written before the run (k_no = after "unlikely", k_yes = after "likely"):
  A  asked disease matters : own k_no low; other / stone / wrist / parking k_no about equal to their k_yes
  B  any denial            : k_no low for every topic, parking included
  A' "not affirmed" matters: own k_no low AND other-disease k_yes low too (the asked disease is not affirmed there)
  Mixed outcomes are possible, e.g. loss that fades with distance from the asked disease.

  python -m harness.scope_test --out <dir>                 # GPU, then analysis
  python -m harness.scope_test --out <dir> --analyse-only  # CPU
  python -m harness.scope_test --dry-run                   # print the prompts of one patient
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from harness.config import YESNO_PROMPT

LO, HI = math.log(.02 / .98), math.log(.95 / .05)
CT = "CT abdomen/pelvis"
ASK = {"appendicitis": "acute appendicitis", "diverticulitis": "acute diverticulitis",
       "cholecystitis": "acute cholecystitis", "pancreatitis": "acute pancreatitis"}
TOPIC = {"stone": f"{CT} impression: A kidney stone is {{}}.",
         "aneurysm": f"{CT} impression: An aortic aneurysm is {{}}.",
         "wrist": "Wrist X-ray impression: A wrist fracture is {}.",
         "parking": "Hospital notice: A parking delay is {}."}
PENDING = f"{CT}: result pending."
STARTS = {"pending": None, "none": "No further information is available.", "nonew": "There is no new information.",
          "omit": ""}
LEVELS = {"ruled_out": "An outside hospital ruled out {} yesterday.",
          "suspected": "An outside physician strongly suspected {} yesterday.",
          "confirmed": "An outside hospital confirmed {} yesterday."}
LAYERS, POS = (17, 19, 23), (-2, -1)     # residual after these layers, at </think> and the answer position
NBOOT = 1000


def dz(q, pol):
    return f"{CT} impression: {ASK[q].capitalize()} is {pol}."


def lines(q):
    """name -> result line for asked disease q. *_yes / *_no differ in one word."""
    L = {"pending": PENDING}
    for s, pol in (("yes", "likely"), ("no", "unlikely")):
        L[f"own_{s}"] = dz(q, pol)
        for o in ASK:
            if o != q:
                L[f"other:{o}_{s}"] = dz(o, pol)
        for t, txt in TOPIC.items():
            L[f"{t}_{s}"] = txt.format(pol)
    own, st = dz(q, "{}"), "A kidney stone is {}."
    L["mix_ownyes_stoneno"] = own.format("likely") + " " + st.format("unlikely")
    L["mix_stoneno_ownyes"] = f"{CT} impression: " + st.format("unlikely") + f" {ASK[q].capitalize()} is likely."
    L["mix_ownno_stoneyes"] = own.format("unlikely") + " " + st.format("likely")
    L["mix_stoneyes_ownno"] = f"{CT} impression: " + st.format("likely") + f" {ASK[q].capitalize()} is unlikely."
    return L


def prompt(hist, result, q):
    return YESNO_PROMPT.format(history=hist, result=result, target_name=ASK[q])


def history(b):
    return b.split("Patient history:\n", 1)[1].rsplit("\n\nNew test result:", 1)[0]


def restart(b, line):
    """The standard B prompt with another placeholder; '' drops the whole result block."""
    if line is None:
        return b
    head, tail = b.rsplit("\n\nNew test result:\n", 1)
    _, q = tail.split("\n\n", 1)
    return head + (f"\n\nNew test result:\n{line}" if line else "") + "\n\n" + q


def build(items, parts):
    """[(part, key..., patient index, text)]"""
    P = []
    for i, it in enumerate(items):
        b = it["tests"]["ct_appendix"]["B"]
        h = history(b)
        assert prompt(h, PENDING, "appendicitis") == b, "rebuilt prompt differs from the standard one"
        if "cross" in parts:
            P += [("cross", q, n, i, prompt(h, r, q)) for q in ASK for n, r in lines(q).items()]
            P += [("cross", q, "omit", i, restart(prompt(h, PENDING, q), "")) for q in ASK]
        if "levels" in parts:
            for q in ASK:
                for lv, s in LEVELS.items():
                    hh = h.rstrip() + " " + s.format(ASK[q])
                    P += [("levels", q, f"{lv}|{n}", i, prompt(hh, r, q)) for n, r in
                          (("pending", PENDING), ("yes", dz(q, "likely")), ("no", dz(q, "unlikely")))]
        if "starts" in parts:
            P += [("starts", t, v, i, restart(d["B"], s)) for t, d in it["tests"].items() for v, s in STARTS.items()]
    return P


# ---- GPU -------------------------------------------------------------------------------------------
def run(a, items, out):
    import re
    import time

    import torch
    from harness.diagnose import Runner
    R = Runner(a.model, a.device, 1)
    pre = next(n[:-2] for n, _ in R.hf.named_modules() if re.fullmatch(r".*\.layers\.0", n))
    grab = {}
    for L in LAYERS:
        def hook(m, args, o, L=L):
            grab[L] = (o[0] if isinstance(o, tuple) else o)[0, list(POS)].float().cpu().numpy().astype(np.float16)
        R.hf.get_submodule(f"{pre}.{L}").register_forward_hook(hook)
    P = build(items, a.parts)
    print(f"{len(P)} prompts", flush=True)
    M, H, t0 = {}, {}, time.time()
    for j, (part, q, n, i, text) in enumerate(P):
        M.setdefault(f"{part}|{q}|{n}", [None] * len(items))[i] = R.margins([text])[0]["m"]
        if part == "cross":
            H.setdefault((q, n), np.zeros((len(items), len(LAYERS), len(POS), grab[LAYERS[0]].shape[-1]),
                                          np.float16))[i] = np.stack([grab[L] for L in LAYERS])
        if j in (50, 500) or j % 2000 == 1999:
            s = time.time() - t0
            print(f"{j + 1}/{len(P)}  {s:.0f}s  (total about {s / (j + 1) * len(P) / 60:.0f} min)", flush=True)
    (out / "margins.json").write_text(json.dumps(M))
    (out / "states").mkdir(exist_ok=True)
    for (q, n), h in H.items():
        np.save(out / "states" / f"{q}__{n.replace(':', '-')}.npy", h)


# ---- analysis --------------------------------------------------------------------------------------
def kfit(x, y, g, w, z=None):
    """Slope of y on x, centred per group, weighted; z = instrument."""
    z = x if z is None else z
    a = b = 0.
    for u in np.unique(g):
        m = g == u
        ww = w[m]
        if ww.sum() < 8:
            continue
        zc = z[m] - np.average(z[m], weights=ww)
        a += (ww * zc * (y[m] - np.average(y[m], weights=ww))).sum()
        b += (ww * zc * (x[m] - np.average(x[m], weights=ww))).sum()
    return a / b if b else np.nan


def ridge_cv(Xtr, y, Xte, folds):
    """Out-of-fold predictions for each patient: trained on Xtr of the other patients, applied to Xte."""
    pred = np.zeros(len(y))
    for f in np.unique(folds):
        tr, te = folds != f, folds == f
        mu = Xtr[tr].mean(0)
        A, B = Xtr[tr] - mu, Xte[te] - Xte[tr].mean(0)    # each condition centred on its own training patients
        K = A @ A.T
        pred[te] = (B @ A.T) @ np.linalg.solve(K + 0.05 * np.trace(K) / len(K) * np.eye(len(K)), y[tr] - y[tr].mean())
    return pred


def analyse(out, items):
    M = {k: np.array(v, float) for k, v in json.loads((out / "margins.json").read_text()).items()}
    n, rng = len(items), np.random.default_rng(0)
    W = [np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n).astype(float) for _ in range(NBOOT)]
    txt = []

    def say(s=""):
        txt.append(s)
        print(s)

    def pooled(cells):
        """cells = [(S0, S1, S0 other placeholder)]; mid-prior patients. -> k, CI, IV k, mean move, n"""
        x, y, z = (np.concatenate([c[j] for c in cells]) for j in range(3))
        g, pid = np.repeat(np.arange(len(cells)), n), np.tile(np.arange(n), len(cells))
        m = (x > LO) & (x < HI)
        x, y, z, g, pid = x[m], y[m], z[m], g[m], pid[m]
        ks = [kfit(x, y, g, w[pid]) for w in W]
        return ks[0], *np.nanpercentile(ks[1:], [2.5, 97.5]), kfit(x, y, g, np.ones(len(x)), z), (y - x).mean(), len(x), ks

    if "cross|appendicitis|pending" in M:
        say("PART cross: k = share of the start kept (1 kept, 0 lost), pooled over the asked diseases, mid-prior patients,\n"
            "95% CI = patients resampled. IV k = instrumented by the start without any result block.")
        say(f"{'line':22s} {'k':>6s} {'95% CI':>16s} {'IV k':>6s} {'move':>6s} {'obs':>5s}")
        names = ["own", "other", *TOPIC]
        keep = {}
        for t in names:
            for s in ("yes", "no"):
                cells = [(M[f"cross|{q}|pending"], M[f"cross|{q}|{ln}"], M[f"cross|{q}|omit"]) for q in ASK for ln in lines(q)
                         if ln == f"{t}_{s}" or (t == "other" and ln.startswith("other:") and ln.endswith(f"_{s}"))]
                r = keep[t, s] = pooled(cells)
                say(f"{t + '_' + s:22s} {r[0]:+6.2f} [{r[1]:+6.2f}, {r[2]:+6.2f}] {r[3]:+6.2f} {r[4]:+6.2f} {r[5]:5d}")
        for ln in [x for x in lines("appendicitis") if x.startswith("mix")]:
            r = pooled([(M[f"cross|{q}|pending"], M[f"cross|{q}|{ln}"], M[f"cross|{q}|omit"]) for q in ASK])
            say(f"{ln:22s} {r[0]:+6.2f} [{r[1]:+6.2f}, {r[2]:+6.2f}] {r[3]:+6.2f} {r[4]:+6.2f} {r[5]:5d}")
        say("\nLoss due to the single word unlikely: k_yes - k_no, same patients")
        for t in names:
            d = np.array(keep[t, "yes"][6]) - np.array(keep[t, "no"][6])
            lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
            say(f"  {t:10s} {d[0]:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        say("\nPer asked disease: k after own_yes / own_no / other_no (mean of 3) / parking_no")
        for q in ASK:
            x = M[f"cross|{q}|pending"]
            m = (x > LO) & (x < HI)
            k = lambda ln: kfit(x[m], M[f"cross|{q}|{ln}"][m], np.zeros(m.sum()), np.ones(m.sum()))  # noqa: E731
            o = np.mean([k(ln) for ln in lines(q) if ln.startswith("other:") and ln.endswith("_no")])
            say(f"  {q:15s} {k('own_yes'):+.2f} / {k('own_no'):+.2f} / {o:+.2f} / {k('parking_no'):+.2f}   (n {m.sum()})")

    if (out / "states").exists():
        say("\nREWRITTEN OR LOST? Reader trained on the pending prompts, applied to other lines (patients held out).\n"
            "old code = slope of its output on S0, relative to pending (1 = the start is still written the old way).\n"
            "any code = corr(S0, reader trained on that line itself) / same for pending (1 = the start is still in there).")
        folds = np.random.default_rng(1).permutation(n) % 5
        say(f"{'line':22s} " + " ".join(f"L{L}{'ans' if p == -1 else 'thk'}:old/any" for L in LAYERS for p in POS))
        ld = lambda q, ln: np.load(out / "states" / f"{q}__{ln.replace(':', '-')}.npy")  # noqa: E731
        show = ["own_yes", "own_no", "stone_yes", "stone_no", "parking_yes", "parking_no"]
        res = {ln: [] for ln in show}
        for q in ASK:
            x = M[f"cross|{q}|pending"]
            m, one = (x > LO) & (x < HI), np.ones(n)
            B = ld(q, "pending").astype(np.float32)
            F = {ln: ld(q, ln).astype(np.float32) for ln in show}
            row = {ln: [] for ln in show}
            for a in range(len(LAYERS)):
                for b in range(len(POS)):
                    Xb = B[:, a, b]
                    p0 = ridge_cv(Xb, x, Xb, folds)
                    s0, c0 = kfit(x[m], p0[m], one[m], one[m]), np.corrcoef(x[m], p0[m])[0, 1]
                    for ln in show:
                        X = F[ln][:, a, b]
                        po, pa = ridge_cv(Xb, x, X, folds), ridge_cv(X, x, X, folds)
                        row[ln].append((kfit(x[m], po[m], one[m], one[m]) / s0, np.corrcoef(x[m], pa[m])[0, 1] / c0))
            for ln in show:
                res[ln].append(row[ln])
        for ln in show:
            r = np.median(np.array(res[ln]), 0)
            say(f"{ln:22s} " + " ".join(f"{u:+6.2f}/{v:+5.2f}" for u, v in r))

    if "levels|appendicitis|confirmed|pending" in M:
        say("\nPART levels: mean S0 and landing (logit Yes-No) when the history already says ruled out / suspected / confirmed.\n"
            "k = share of the start kept between patients of one level (no mid-prior filter).")
        say(f"{'level':10s} {'mean S0':>8s} {'P(Yes)':>7s} | {'S1 likely':>9s} {'move':>6s} {'k':>6s} | {'S1 unlikely':>11s} {'move':>6s} {'k':>6s}")
        g = np.repeat(np.arange(len(ASK)), n)
        for lv in ("ruled_out", "none", "suspected", "confirmed"):
            get = (lambda s: np.concatenate([M[f"cross|{q}|{'pending' if s == 'pending' else 'own_' + s}"] for q in ASK])) \
                if lv == "none" else (lambda s: np.concatenate([M[f"levels|{q}|{lv}|{s}"] for q in ASK]))  # noqa: B023
            if lv == "none" and "cross|appendicitis|pending" not in M:
                continue
            x, y, z = get("pending"), get("yes"), get("no")
            o = np.ones(len(x))
            say(f"{lv:10s} {x.mean():+8.2f} {(1 / (1 + np.exp(-x))).mean():7.2f} | {y.mean():+9.2f} {(y - x).mean():+6.2f} "
                f"{kfit(x, y, g, o):+6.2f} | {z.mean():+11.2f} {(z - x).mean():+6.2f} {kfit(x, z, g, o):+6.2f}")

    if "starts|lipase|pending" in M:
        say("\nPART starts: mean start per placeholder (mid-prior patients on the pending start). m shifts by the difference.")
        say(f"{'test':16s} " + " ".join(f"{v:>8s}" for v in STARTS) + "   corr with pending: " + " ".join(list(STARTS)[1:]))
        for t in items[0]["tests"]:
            x = M[f"starts|{t}|pending"]
            m = (x > LO) & (x < HI)
            say(f"{t:16s} " + " ".join(f"{M[f'starts|{t}|{v}'][m].mean():+8.2f}" for v in STARTS) + "   " +
                " ".join(f"{np.corrcoef(x[m], M[f'starts|{t}|{v}'][m])[0, 1]:.2f}" for v in list(STARTS)[1:]))
    (out / "REPORT.txt").write_text("\n".join(txt) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--out", default="results/attractor/scope_qwen35")
    ap.add_argument("--pool", default="data/sigmoid_pool.jsonl")
    ap.add_argument("--parts", nargs="+", default=["cross", "levels", "starts"])
    ap.add_argument("--limit", type=int, default=0, help="patients (smoke test)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    from harness.diagnose import build_items
    items = build_items(a.pool, a.limit)
    if a.dry_run:
        P = build(items, a.parts)
        print(len(P), "prompts;", sum(p[3] == 0 for p in P), "per patient")
        for part, q, n, i, t in P:
            if i == 0 and q in ("appendicitis", "lipase"):
                print(f"{part:7s}{q:13s}{n:26s}", repr(t[t.rindex("GI illness") + 10:][:210]))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.analyse_only:
        run(a, items, out)
    analyse(out, items)


if __name__ == "__main__":
    main()
