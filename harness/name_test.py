"""What happens on the disease name in the question, layers 7-11? (PLAN_attractor §3.6.2, follow-up of origin_test.py)

origin_test: taking only the attention outputs on the disease-name tokens from the "asked disease unlikely" prompt makes
the answer stop following the start S0. Open: is the start itself lost there, or does only the trigger arrive there?

Parts
  swap   attention outputs on the name tokens only, from the donor prompt: which layers, and which heads of the full-
         attention layers (3, 7, 11, 15)? Pairs other_no <- own_no and pending <- own_no. k = slope of the answer on S0.
  pswap  residual stream of ANOTHER patient (same question, same result line) on one part of the suffix, after layer L.
         Answer regressed on both starts: "source" high = the start travels through those tokens at that layer.
  probe  residual stream at 5 tokens x layers, all patients: can S0 be read there, in the pending code (old) / at all (any)?
  attn   full-attention layers: how much does the name token look at the disease name / at "likely." / "unlikely." in the
         result line, per head?

  match  the "matching heads" (layers 3, 7, 11; the name token looks at the same disease name in the result line at least
         0.4 more than at another disease's name), swapped as a group on the name tokens, against random groups of heads
         of the same layers; and: in the normal run, forbid the question tokens to look at the result line (full attention).
         Written before the run: if these heads write the change, the group lowers k clearly more than the random groups,
         and blocking rescues k in own_no. (An earlier round blocked question -> result at all full layers: no rescue.)

Predictions written before the run
  T (trigger only)  probe at the name: S0 readable equally well after own_no and other_no; pswap at the name: source about 0
                    (the start does not travel through the name tokens).
  S (start lost)    pswap at the name in pending: source clearly > 0, and the old code at the name drops after own_no only.

  python -m harness.name_test --margins margins.json --out out --parts swap
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from harness.origin_test import SEGS, line_text, pick
from harness.scope_test import ASK, HI, LO, history, kfit, prompt, ridge_cv

PAIRS = {"match": ("other_no", "own_no"), "deny": ("pending", "own_no")}
FULL = (3, 7, 11, 15)
PLINES = ("pending", "own_no")                                  # pswap
PLAY = (5, 7, 9, 11, 13, 15, 17, 19)
XLINES = ("pending", "other_no", "own_no", "own_yes", "stone_yes")   # probe
XLAY = (1, 3, 5, 7, 8, 9, 10, 11, 12, 13, 15, 17, 19)
XPOS = ("have", "name", "only.", "</think>", "last")
NBOOT = 1000


def swap_conditions(nh):
    C = {"none": []}
    C |= {f"upto:{L}": [(l, None) for l in range(L + 1)] for L in (3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15)}
    C |= {f"one:{L}": [(L, None)] for L in range(3, 16)}
    C |= {f"window:{a}-{b}": [(l, None) for l in range(a, b + 1)] for a, b in ((4, 7), (7, 11), (8, 11), (8, 10), (12, 15))}
    C |= {f"0-11 without {L}": [(l, None) for l in range(12) if l != L] for L in range(3, 12)}
    C |= {f"head:{L}.{h}": [(L, h)] for L in FULL for h in range(nh)}
    return C


def run(a, items, out):
    import torch
    from harness.diagnose import Runner
    R = Runner(a.model, a.device, 1)
    nh, hd = R.cfg.num_attention_heads, getattr(R.cfg, "head_dim", R.cfg.hidden_size // R.cfg.num_attention_heads)
    M = json.loads(Path(a.margins).read_text())
    # st: save = {key: tensor on the suffix}; put = {key: [(mask, donor, head)]}; key = ("att" | "head" | "res", layer)
    st = {"n": 0, "save": None, "put": {}, "attn": None}

    def edit(key, h):
        if st["save"] is not None:
            st["save"][key] = h[0, -st["n"]:].clone()
        if key not in st["put"]:
            return None
        h = h.clone()
        for mask, d, hh in st["put"][key]:
            s = h[0, -st["n"]:]                          # a view: writing changes h
            if hh is None:
                s[mask] = d[mask]
            else:
                s[mask, hh * hd:(hh + 1) * hd] = d[mask, hh * hd:(hh + 1) * hd]
        return h

    def out_hook(key):
        def f(m, args, o):
            if key[0] == "att" and isinstance(o, tuple) and st["attn"] is not None and o[1] is not None:
                st["attn"][key[1]] = o[1][0].float()     # heads x queries x keys
            h = edit(key, o[0] if isinstance(o, tuple) else o)
            return None if h is None else (h, *o[1:]) if isinstance(o, tuple) else h
        return f

    def pre_hook(key):
        def f(m, args):
            h = edit(key, args[0])
            return None if h is None else (h, *args[1:])
        return f
    for n, m in R.hf.named_modules():
        if "visual" in n:
            continue
        if g := re.fullmatch(r".*\.layers\.(\d+)\.(self_attn|linear_attn)", n):
            m.register_forward_hook(out_hook(("att", int(g[1]))))
        elif g := re.fullmatch(r".*\.layers\.(\d+)\.self_attn\.o_proj", n):
            m.register_forward_pre_hook(pre_hook(("head", int(g[1]))))
        elif g := re.fullmatch(r".*\.layers\.(\d+)", n):
            m.register_forward_hook(out_hook(("res", int(g[1]))))

    def tokens(text, q):
        full = R.chat(text)
        enc = R.tok(full, add_special_tokens=False, return_offsets_mapping=True)
        s = full.rindex("Does this patient have ")
        n0 = full.index(ASK[q], s)
        n1, e = n0 + len(ASK[q]), full.index("Answer Yes or No only.", s) + 22
        part = ["tmpl" if u >= e else "post" if u >= n1 else "name" if v > n0 else "pre" for u, v in enc.offset_mapping if u >= s]
        return full, enc.offset_mapping, part

    def forward(text, save=False, put=None):
        st.update(save={} if save else None, put=put or {})
        m = R.margins([text])[0]["m"]
        s, st["save"], st["put"] = st["save"], None, {}
        return m, s

    def ready(q, i, names):
        h = history(items[i]["tests"]["ct_appendix"]["B"])
        T = {x: prompt(h, line_text(q, x), q) for x in names}
        part = tokens(T[names[0]], q)[2]
        st["n"] = len(part)
        return T, {s: torch.tensor([p == s for p in part], device=R.device) for s in SEGS} | \
            {"all": torch.ones(len(part), dtype=torch.bool, device=R.device)}

    def timed(rows, f, name):
        t0 = time.time()
        for c, r in enumerate(rows, 1):
            f(*r)
            if c in (1, 5) or c % 25 == 0:
                s = time.time() - t0
                print(f"{name} {c}/{len(rows)}  {s:.0f}s  (total about {s / c * len(rows) / 60:.0f} min)", flush=True)

    obs = pick(M, a.per)
    if a.limit:
        obs = obs[::max(1, len(obs) // a.limit)][:a.limit]

    if "swap" in a.parts:
        C, fh = swap_conditions(nh), (out / "swap.jsonl").open("w")

        def one(q, i):
            names = sorted({x for p in PAIRS.values() for x in p})
            T, mk = ready(q, i, names)
            base, D = {}, {}
            for x in names:
                base[x], D[x] = forward(T[x], save=True)
            row = {"q": q, "i": i, "base": base, "swap": {}}
            for p, (t, d) in PAIRS.items():
                for cn, spec in C.items():
                    put = {("att" if h is None else "head", L): [(mk["name"], D[d]["att" if h is None else "head", L], h)] for L, h in spec}
                    row["swap"][f"{p}|{cn}"] = forward(T[t], put=put)[0]
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        timed(obs, one, "swap")

    if "pswap" in a.parts:
        rng, src = np.random.default_rng(0), {}
        for q in ASK:
            v = [i for k, i in obs if k == q]
            p = rng.permutation(len(v))
            src |= {(q, v[p[j]]): v[p[(j + 1) % len(v)]] for j in range(len(v))}      # one cycle: never the patient itself
        fh = (out / "pswap.jsonl").open("w")

        def one(q, i):
            row = {"q": q, "i": i, "src": src[q, i], "swap": {}}
            for x in PLINES:
                T2, _ = ready(q, src[q, i], [x])
                D = forward(T2[x], save=True)[1]
                T, mk = ready(q, i, [x])
                for L in PLAY:
                    for s in (*SEGS, "all"):
                        row["swap"][f"{x}|{L}|{s}"] = forward(T[x], put={("res", L): [(mk[s], D["res", L], None)]})[0]
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        timed(obs, one, "pswap")

    if "probe" in a.parts:
        todo = [(q, i) for q in ASK for i in (range(len(items)) if not a.limit else range(a.limit))]
        X = {(q, x): np.zeros((len(items), len(XLAY), len(XPOS), R.cfg.hidden_size), np.float16) for q in ASK for x in XLINES}

        def one(q, i):
            T, mk = ready(q, i, list(XLINES))
            end = lambda s: int(mk[s].nonzero()[-1])      # noqa: E731
            pos = [end("pre"), end("name"), end("post"), st["n"] - 2, st["n"] - 1]
            for x in XLINES:
                S = forward(T[x], save=True)[1]
                X[q, x][i] = torch.stack([S["res", L][pos] for L in XLAY]).float().cpu().numpy()
        timed(todo, one, "probe")
        (out / "states").mkdir(exist_ok=True)
        for (q, x), v in X.items():
            np.save(out / "states" / f"{q}__{x}.npy", v)

    if "match" in a.parts:
        mh = ((3, 15), (7, 4), (7, 5), (11, 5), (11, 6), (11, 8), (11, 10))
        rng, G = np.random.default_rng(0), {"matching heads": mh}
        for r in range(5):
            G[f"random heads {r}"] = tuple((L, int(h)) for L in (3, 7, 11) for h in rng.choice(
                [h for h in range(nh) if (L, h) not in mh], sum(l == L for l, _ in mh), replace=False))
        G["full attention 3,7,11"] = tuple((L, None) for L in (3, 7, 11))
        G["linear layers 0-10"] = tuple((L, None) for L in range(11) if L % 4 != 3)
        G["all layers 0-11"] = tuple((L, None) for L in range(12))
        st["block"] = None

        def block(L):
            def f(m, args, kw):
                if st["block"] is None:
                    return None
                T = kw["hidden_states"].shape[1]
                b = torch.full((T, T), torch.finfo(kw["hidden_states"].dtype).min, device=R.device,
                               dtype=kw["hidden_states"].dtype).triu(1)
                for q0, keys in st["block"]:
                    b[torch.tensor(q0, device=R.device)[:, None], torch.tensor(keys, device=R.device)] = torch.finfo(b.dtype).min
                return args, {**kw, "attention_mask": b[None, None]}
            return f
        for n, m in R.hf.named_modules():
            if "visual" not in n and re.fullmatch(r".*\.layers\.\d+\.self_attn", n):
                m.register_forward_pre_hook(block(int(re.search(r"layers\.(\d+)", n)[1])), with_kwargs=True)
        fh = (out / "match.jsonl").open("w")

        def one(q, i):
            T, mk = ready(q, i, ["pending", "other_no", "own_no"])
            base, D = {}, {}
            for x in T:
                base[x], D[x] = forward(T[x], save=True)
            row = {"q": q, "i": i, "base": base, "swap": {}}
            for t, d in (("other_no", "own_no"), ("own_no", "other_no")):
                for g, spec in G.items():
                    put = {}
                    for L, h in spec:
                        k = ("att" if h is None else "head", L)
                        put.setdefault(k, []).append((mk["name"], D[d][k], h))
                    row["swap"][f"{t}<-{d}|{g}"] = forward(T[t], put=put)[0]
            for x in ("own_no", "other_no"):
                full, off, part = tokens(T[x], q)
                r0 = full.rindex("New test result:\n") + len("New test result:\n")
                r1 = full.index("\n\nDoes this patient", r0)
                w, n0, s0 = full.index(" is ", r0), full.index("impression: ", r0) + len("impression: "), len(off) - len(part)
                at = lambda u0, u1: [k for k, (u, v) in enumerate(off) if v > u0 and u < u1]   # noqa: E731
                name, sfx = [s0 + k for k, p in enumerate(part) if p == "name"], list(range(s0, len(off)))
                for lab, qs, ks in (("nothing (check)", name, []), ("name -> result name", name, at(n0, w)),
                                    ("name -> whole result", name, at(r0, r1)), ("question and after -> whole result", sfx, at(r0, r1))):
                    st["block"] = [(qs, ks)] if ks else []
                    row["swap"][f"block {x}|{lab}"] = forward(T[x])[0]
                st["block"] = None
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        timed(obs, one, "match")

    if "attn" in a.parts:
        R.hf.set_attn_implementation("eager")
        fh = (out / "attn.jsonl").open("w")

        def one(q, i):
            T, _ = ready(q, i, ["own_no", "own_yes", "other_no"])
            row = {"q": q, "i": i, "attn": {}}
            for x, t in T.items():
                full, off, part = tokens(t, q)
                r0 = full.rindex("New test result:\n") + len("New test result:\n")
                r1 = full.index("\n\nDoes this patient", r0)
                w = full.index(" is ", r0)
                n0 = full.index("impression: ", r0) + len("impression: ")
                at = lambda u0, u1: [k for k, (u, v) in enumerate(off) if v > u0 and u < u1]   # noqa: E731
                groups = {"result name": at(n0, w), "result polarity": at(w + 4, r1)}
                qi = len(off) - len(part) + max(k for k, p in enumerate(part) if p == "name")
                st["attn"] = {}
                forward(t)
                row["attn"][x] = {f"{L}|{g}": st["attn"][L][:, qi, ix].sum(-1).tolist() for L in FULL for g, ix in groups.items()}
                st["attn"] = None
            fh.write(json.dumps(row) + "\n")
        timed(obs, one, "attn")


# ---- analysis --------------------------------------------------------------------------------------
def analyse(out, margins):
    M = json.loads(Path(margins).read_text())
    S0 = {q: np.array(M[f"cross|{q}|pending"], float) for q in ASK}
    rd = lambda f: [json.loads(x) for x in (out / f).read_text().splitlines()]      # noqa: E731
    txt = []

    def say(s=""):
        txt.append(s)
        print(s)

    def boots(rows):
        pid, rng = np.array([r["i"] for r in rows]), np.random.default_rng(0)
        pats = np.unique(pid)
        W = [np.ones(len(rows))]
        for _ in range(NBOOT):
            n = np.bincount(rng.choice(pats, len(pats)), minlength=pid.max() + 1)
            W.append(n[pid].astype(float))
        return W

    def centred(v, g, w):
        v = v.astype(float).copy()
        for q in np.unique(g):
            m = g == q
            if w[m].sum():
                v[m] -= np.average(v[m], weights=w[m])
        return v

    def slopes(Xs, y, g, w):
        A = np.stack([centred(x, g, w) for x in Xs], 1)
        return np.linalg.lstsq(A.T @ (A * w[:, None]), A.T @ (centred(y, g, w) * w), rcond=None)[0]

    if (out / "swap.jsonl").exists():
        rows = rd("swap.jsonl")
        W, g = boots(rows), np.array([r["q"] for r in rows])
        x = np.array([r["base"]["pending"] for r in rows])
        K = {}
        for c in rows[0]["swap"]:
            y = np.array([r["swap"][c] for r in rows])
            K[c] = np.array([slopes([x], y, g, w)[0] for w in W])
        say(f"PART swap ({len(rows)} cases): k after taking the attention outputs on the NAME tokens only from 'asked disease unlikely'.")
        say("change = k - k without swap, same patients.")
        say(f"{'condition':18s}" + "".join(f"{p + ' ' + t + '<-' + d:>44s}" for p, (t, d) in PAIRS.items()))
        cell = lambda v: f"{v[0]:+.2f} [{np.percentile(v[1:], 2.5):+.2f},{np.percentile(v[1:], 97.5):+.2f}]"   # noqa: E731
        conds = [c.split("|")[1] for c in K if c.startswith("match|")]
        for c in [c for c in conds if not c.startswith("head")]:
            say(f"{c:18s}" + "".join(f"{cell(K[f'{p}|{c}']) + '  change ' + cell(K[f'{p}|{c}'] - K[f'{p}|none']):>44s}" for p in PAIRS))
        hs = sorted([c for c in conds if c.startswith("head")], key=lambda c: K[f"match|{c}"][0])
        say("Heads, the 10 that lower k most in 'match' (of %d):" % len(hs))
        for c in hs[:10]:
            say(f"{c:18s}" + "".join(f"{cell(K[f'{p}|{c}']) + '  change ' + cell(K[f'{p}|{c}'] - K[f'{p}|none']):>44s}" for p in PAIRS))

    if (out / "match.jsonl").exists():
        rows = rd("match.jsonl")
        W, g = boots(rows), np.array([r["q"] for r in rows])
        x = np.array([r["base"]["pending"] for r in rows])
        say(f"\nPART match ({len(rows)} cases): k [95% CI] (move)")
        for c, get in [(f"no swap {b}", lambda r, b=b: r["base"][b]) for b in ("other_no", "own_no")] + \
                [(c, lambda r, c=c: r["swap"][c]) for c in rows[0]["swap"]]:
            y = np.array([get(r) for r in rows])
            k = np.array([slopes([x], y, g, w)[0] for w in W])
            say(f"  {c:58s}{k[0]:+.2f} [{np.percentile(k[1:], 2.5):+.2f},{np.percentile(k[1:], 97.5):+.2f}] ({(y - x).mean():+.1f})")

    if (out / "pswap.jsonl").exists():
        rows = rd("pswap.jsonl")
        W, g = boots(rows), np.array([r["q"] for r in rows])
        own, so = (np.array([S0[r["q"]][r[k]] for r in rows]) for k in ("i", "src"))
        say(f"\nPART pswap ({len(rows)} cases): residual of another patient on part of the suffix, after layer L. Answer follows own / source start:")
        for x in PLINES:
            say(f" line {x}")
            say(f"  {'L':>3s}" + "".join(f"{s:>30s}" for s in (*SEGS, "all")))
            for L in PLAY:
                c = []
                for s in (*SEGS, "all"):
                    y = np.array([r["swap"][f"{x}|{L}|{s}"] for r in rows])
                    B = np.array([slopes([own, so], y, g, w) for w in W[:301]])
                    c.append(f"{B[0, 0]:+.2f} / {B[0, 1]:+.2f} [{np.percentile(B[1:, 1], 2.5):+.2f},{np.percentile(B[1:, 1], 97.5):+.2f}]")
                say(f"  {L:3d}" + "".join(f"{s:>30s}" for s in c))

    if (out / "states").exists():
        n = len(S0["appendicitis"])
        folds = np.random.default_rng(1).permutation(n) % 5
        say("\nPART probe: reading S0 from the residual stream (patients held out). any = correlation with S0 of a reader trained on that"
            "\nline; old = slope of the reader trained on pending prompts, relative to pending. Median over the 4 asked diseases.")
        res = {}
        for q in ASK:
            x = S0[q]
            m, o = (x > LO) & (x < HI), np.ones(n)
            F = {l: np.load(out / "states" / f"{q}__{l}.npy").astype(np.float32) for l in XLINES}
            for a in range(len(XLAY)):
                for b in range(len(XPOS)):
                    Xb = F["pending"][:, a, b]
                    p0 = ridge_cv(Xb, x, Xb, folds)
                    s0 = kfit(x[m], p0[m], o[m], o[m])
                    for l in XLINES:
                        X = F[l][:, a, b]
                        po, pa = ridge_cv(Xb, x, X, folds), ridge_cv(X, x, X, folds)
                        res.setdefault((b, a, l), []).append((np.corrcoef(x[m], pa[m])[0, 1], kfit(x[m], po[m], o[m], o[m]) / s0))
        for b, p in enumerate(XPOS):
            say(f" token '{p}'   any / old")
            say(f"  {'L':>3s}" + "".join(f"{l:>16s}" for l in XLINES))
            for a, L in enumerate(XLAY):
                say(f"  {L:3d}" + "".join("{:>16s}".format("%+.2f / %+.2f" % tuple(np.median(res[b, a, l], 0))) for l in XLINES))

    if (out / "attn.jsonl").exists():
        rows = rd("attn.jsonl")
        say(f"\nPART attn ({len(rows)} cases): share of the last name token's attention on the result's disease name / polarity word.")
        say("Heads whose attention to the result's disease name differs most between own_no and other_no:")
        A = {(x, k): np.mean([r["attn"][x][k] for r in rows], 0) for x in rows[0]["attn"] for k in rows[0]["attn"][x]}
        hh = [(L, h) for L in FULL for h in range(len(A["own_no", f"{L}|result name"]))]
        d = lambda L, h: A["own_no", f"{L}|result name"][h] - A["other_no", f"{L}|result name"][h]      # noqa: E731
        say(f"  {'head':8s}{'own_no':>18s}{'own_yes':>18s}{'other_no':>18s}   (name / polarity)")
        for L, h in sorted(hh, key=lambda t: -abs(d(*t)))[:12]:
            say(f"  {f'{L}.{h}':8s}" + "".join(f"{A[x, f'{L}|result name'][h]:11.3f} /{A[x, f'{L}|result polarity'][h]:5.3f}" for x in ("own_no", "own_yes", "other_no")))
    (out / "REPORT.txt").write_text("\n".join(txt) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--margins", default="results/attractor/scope_qwen35/margins.json")
    ap.add_argument("--out", default="results/attractor/name_qwen35")
    ap.add_argument("--pool", default="data/sigmoid_pool.jsonl")
    ap.add_argument("--parts", nargs="+", default=["swap", "pswap", "probe", "attn"])
    ap.add_argument("--per", type=int, default=25, help="patients per asked disease")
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
