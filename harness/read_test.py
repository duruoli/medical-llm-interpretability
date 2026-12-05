"""Qwen3.5-9B: where do layers 14-18 on the tail READ the start from, and why not under "unlikely"? (PLAN_attractor §3.6.8)

§3.6.5: the patient part of the attention outputs of layers 14-18 on the tail (tokens after the word likely / unlikely)
carries the start into the answer under "X is likely" (k 0.54) and not under "X is unlikely" (0.11).

Read-path patching. For the attention modules of layers 14-18 only, the INPUT (after the layer norm) at chosen tokens
after the history is replaced; then every output before the tail is put back to its unpatched value, so only what the
tail tokens compute from those inputs changes. Everything after the history has the same tokens for every patient
(same asked disease, same line), so segments can be swapped between patients:
  hdr "New test result:" | rpre "CT abdomen/pelvis impression:" | rname disease name | ris "is" | verdict likely/unlikely
  dot ".", end of line | qpre "Does this patient have" | qname disease name | qpost "?  Answer Yes or No only." | tmpl
  groups: pre_tail = hdr..verdict (read only as sources) ; tail = dot..tmpl (sources AND the readers themselves) ; after = all
Replacement:
  mean:S   mean over the patients (same disease, same line)   -> patient information in S removed, for layers 14-18
  other:S  another patient (same line)                        -> the answer must follow that patient's start if S carries it
  cross:S  the same patient's other line                      -> content under the other verdict
The history itself differs between patients and is never replaced: if mean:after leaves k up, the tail reads the
history directly.

Written before the run
  source   in "likely": the segments whose mean:S lowers k by at least half of what mean:after removes are the source;
           other:S must then follow the other patient's start (>= 0.3). Expected from §3.6.2-3.6.3: rname or qname.
  history  mean:after lowers k in "likely" by less than half -> the start is read from the history directly
  why not  in "unlikely": cross:pre_tail raises k (>= 0.3) and cross:tail does not -> the content read differs
           cross:tail raises k and cross:pre_tail does not -> the readers do not take it (not read)
           both partly -> both
  check    mean / cross on no token = no change; cross:after in "unlikely" brings k close to "likely" through layers 14-18
           only (it may not reach 0.54: layers 19+ are not swapped)

  python -m harness.read_test --margins results/attractor/scope_qwen35/margins.json --out <dir> [--per 25] [--limit 4]
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from harness.origin_test import line_text, pick
from harness.scope_test import ASK, history, prompt

LAYERS = range(14, 19)
SEGS = ("hdr", "rpre", "rname", "ris", "verdict", "dot", "qpre", "qname", "qpost", "tmpl")
GROUPS = {"pre_tail": SEGS[:5], "tail": SEGS[5:], "after": SEGS}
LINE = {"yes": "own_yes", "no": "own_no"}
NBOOT = 500


def conds():
    C = ["none"] + [f"mean:{s}" for s in (*SEGS, *GROUPS)] + [f"other:{g}" for g in GROUPS]
    return C + [f"cross:{s}" for s in (*SEGS, *GROUPS)]


def run(a, items, out):
    import torch
    from harness.diagnose import Runner
    R = Runner(a.model, a.device, 1)
    obs = pick(json.loads(Path(a.margins).read_text()), a.per)
    if a.limit:
        obs = [o for q in ASK for o in [x for x in obs if x[0] == q][:a.limit]]
    st = {"save": None, "inp": {}, "keep": None}           # keep: (a0, t0, {L: outputs on a0..t0})

    def pre(L):
        def f(m, args, kw):
            hs = kw["hidden_states"]
            if st["save"] is not None:
                st["save"]["in", L] = hs[0, st["a0"]:].clone()
            if L in st["inp"]:
                hs = hs.clone()
                idx, val = st["inp"][L]
                hs[0, idx] = val.to(hs.dtype)
                kw = {**kw, "hidden_states": hs}
                return args, kw
            return None
        return f

    def post(L):
        def f(m, args, o):
            h = o[0] if isinstance(o, tuple) else o
            if st["save"] is not None:
                st["save"]["out", L] = h[0, st["a0"]:].clone()
            if st["keep"] is None:
                return None
            a0, t0, K = st["keep"]
            h = h.clone()
            h[0, a0:t0] = K[L]
            return (h, *o[1:]) if isinstance(o, tuple) else h
        return f
    hooked = set()
    for name, m in R.hf.named_modules():
        g = re.fullmatch(r".*\.layers\.(\d+)\.(self_attn|linear_attn)", name)
        if g and "visual" not in name and int(g[1]) in LAYERS:
            m.register_forward_pre_hook(pre(int(g[1])), with_kwargs=True)
            m.register_forward_hook(post(int(g[1])))
            hooked.add(int(g[1]))
    assert hooked == set(LAYERS), hooked

    def segs(text, q, hist):
        full = R.chat(text)
        enc = R.tok(full, add_special_tokens=False, return_offsets_mapping=True)
        h1 = full.index(hist) + len(hist)
        l0 = full.rindex("New test result:\n") + len("New test result:\n")
        n0 = full.index(ASK[q].capitalize(), l0)
        n1 = n0 + len(ASK[q])
        v0 = full.index("likely.", n1)
        v0 = v0 - 2 if full[v0 - 2:v0] == "un" else v0
        v0 = full.rindex(" ", n1, v0 + 1)
        v1 = full.index(".", v0)
        s = full.rindex("Does this patient have ")
        q0 = full.index(ASK[q], s)
        q1, e = q0 + len(ASK[q]), full.index("Answer Yes or No only.", s) + len("Answer Yes or No only.")
        bounds = [("hdr", h1), ("rpre", l0), ("rname", n0), ("ris", n1), ("verdict", v0), ("dot", v1), ("qpre", s),
                  ("qname", q0), ("qpost", q1), ("tmpl", e)]
        lab = []
        for u, _ in enc.offset_mapping:
            lab.append(next((nm for nm, b in reversed(bounds) if u >= b), None))
        a0 = lab.index("hdr")
        assert all(x is not None for x in lab[a0:]) and all(x is None for x in lab[:a0])
        ids = enc.input_ids
        return {"a0": a0, "t0": lab.index("dot"), "n": len(ids),
                "pos": {sg: [j for j, x in enumerate(lab) if x == sg] for sg in SEGS},
                "tok": {sg: [ids[j] for j, x in enumerate(lab) if x == sg] for sg in SEGS}}

    def forward(text, Sg, save=False, inp=None, keep=None):
        st.update(save={} if save else None, inp=inp or {}, keep=keep, a0=Sg["a0"])
        m = R.margins([text])[0]["m"]
        s = st["save"]
        st.update(save=None, inp={}, keep=None)
        return m, s
    C = conds()
    fh, t0, c = (out / "rows.jsonl").open("w"), time.time(), 0
    for q in ASK:
        pats = [i for k, i in obs if k == q]
        T, Sg, D, base = {}, {}, {}, {}
        for i in pats:
            h = history(items[i]["tests"]["ct_appendix"]["B"])
            T[i] = {x: prompt(h, line_text(q, x), q) for x in ("pending", *LINE.values())}
            base[i] = {"pending": R.margins([T[i]["pending"]])[0]["m"]}
            for v, x in LINE.items():
                Sg[i, v] = segs(T[i][x], q, h)
                base[i][v], D[i, v] = forward(T[i][x], Sg[i, v], save=True)
        ref = {v: Sg[pats[0], v]["tok"] for v in LINE}
        for i in pats:
            for v in LINE:
                assert Sg[i, v]["tok"] == ref[v], f"segment tokens differ between patients ({q}, {i}, {v})"
        same_len = {sg: len(ref["yes"][sg]) == len(ref["no"][sg]) for sg in SEGS}
        # inputs per segment, relative to a0 (same layout for every patient of this disease and line)
        rel = {(i, v): {sg: [p - Sg[i, v]["a0"] for p in Sg[i, v]["pos"][sg]] for sg in SEGS} for i in pats for v in LINE}
        M = {v: {L: torch.stack([D[i, v]["in", L] for i in pats]).float().mean(0) for L in LAYERS} for v in LINE}
        perm = np.random.default_rng(0).permutation(len(pats))
        src = {pats[perm[j]]: pats[perm[(j + 1) % len(pats)]] for j in range(len(pats))}
        for i in pats:
            row = {"q": q, "i": i, "src": src[i], "base": base[i], "patch": {}}
            for v in LINE:
                w = "no" if v == "yes" else "yes"
                S, a0 = Sg[i, v], Sg[i, v]["a0"]
                keep = (a0, S["t0"], {L: D[i, v]["out", L][:S["t0"] - a0] for L in LAYERS})
                for cn in C:
                    if cn == "none":
                        row["patch"][f"{v}|{cn}"] = forward(T[i][LINE[v]], S, keep=keep)[0]
                        continue
                    kind, g = cn.split(":")
                    sg = GROUPS.get(g, (g,))
                    if kind == "cross" and not all(same_len[x] for x in sg):
                        continue
                    idx = [p for x in sg for p in rel[i, v][x]]
                    if kind == "mean":
                        val = {L: M[v][L][idx] for L in LAYERS}
                    elif kind == "other":
                        val = {L: D[src[i], v]["in", L][idx] for L in LAYERS}
                    else:
                        val = {L: D[i, w]["in", L][[p for x in sg for p in rel[i, w][x]]] for L in LAYERS}
                    inp = {L: ([a0 + p for p in idx], val[L]) for L in LAYERS}
                    row["patch"][f"{v}|{cn}"] = forward(T[i][LINE[v]], S, inp=inp, keep=keep)[0]
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            c += 1
            if c in (1, 3) or c % 10 == 0:
                s = time.time() - t0
                print(f"{c}/{len(obs)}  {s:.0f}s  (total about {s / c * len(obs) / 60:.0f} min)", flush=True)


def analyse(out):
    rows = [json.loads(v) for v in (out / "rows.jsonl").read_text().splitlines()]
    S0 = {(r["q"], r["i"]): r["base"]["pending"] for r in rows}
    g, pid = np.array([r["q"] for r in rows]), np.array([r["i"] for r in rows])
    own, so = np.array([S0[r["q"], r["i"]] for r in rows]), np.array([S0[r["q"], r["src"]] for r in rows])
    rng, P = np.random.default_rng(0), np.unique(pid)
    W = [np.ones(len(rows))] + [np.bincount(rng.choice(P, len(P)), minlength=pid.max() + 1)[pid].astype(float) for _ in range(NBOOT)]

    def fit(y, w, two=False):
        A, z = np.stack([own, so] if two else [own], 1).astype(float), np.array(y, float)
        for q in np.unique(g):
            m = g == q
            if w[m].sum():
                A[m] -= np.average(A[m], axis=0, weights=w[m])
                z[m] -= np.average(z[m], weights=w[m])
        return np.linalg.lstsq(A.T @ (A * w[:, None]), A.T @ (z * w), rcond=None)[0]

    def cell(y, two=False, j=-1):
        B = np.array([fit(y, w, two)[j] for w in W])
        return f"{B[0]:+.2f} [{np.percentile(B[1:], 2.5):+.2f},{np.percentile(B[1:], 97.5):+.2f}]"
    L = [f"{len(rows)} patient-questions. k = slope of the answer on S0 within disease [95% CI, patients resampled]; (move) = mean answer - mean S0.",
         "Only the inputs of the attention modules of layers 14-18 are replaced; outputs before the tail are put back."]
    chk = max(abs(r["patch"][f"{v}|none"] - r["base"][v]) for r in rows for v in LINE)
    L.append(f"Check, hooks on but nothing replaced: largest change {chk:.3f} logit")
    for x in ("pending", *LINE):
        y = np.array([r["base"][x] for r in rows])
        L.append(f"  no patch {x:8s} k {cell(y)}  ({(y - own).mean():+.1f})")
    L.append(f"\n{'condition':16s}{'in the likely prompt':>36s}{'in the unlikely prompt':>36s}")
    for cn in conds()[1:]:
        c = []
        for v in LINE:
            key = f"{v}|{cn}"
            if not all(key in r["patch"] for r in rows):
                c.append("n/a")
                continue
            y = np.array([r["patch"][key] for r in rows])
            s = f"{cell(y)} ({(y - own).mean():+.1f})"
            if cn.startswith("other:"):
                s = f"own {cell(y, True, 0)} / other {cell(y, True, 1)}"
            c.append(s)
        L.append(f"{cn:16s}" + "".join(f"{s:>36s}" if len(s) < 36 else f"  {s}" for s in c))
    print("\n".join(L))
    (out / "REPORT.txt").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--margins", default="results/attractor/scope_qwen35/margins.json")
    ap.add_argument("--out", default="results/attractor/read_qwen35")
    ap.add_argument("--pool", default="data/sigmoid_pool.jsonl")
    ap.add_argument("--per", type=int, default=25, help="patients per asked disease")
    ap.add_argument("--limit", type=int, default=0, help="patients per disease (smoke test)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.analyse_only:
        from harness.diagnose import build_items
        run(a, build_items(a.pool, 0), out)
    analyse(out)


if __name__ == "__main__":
    main()
