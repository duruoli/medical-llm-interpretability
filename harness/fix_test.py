"""Qwen3.5-9B: one add-back fix for every domain? (PLAN_attractor §3.7)

Mechanism (§3.6.4-3.6.5, medical): on the tail (the question and the template after the result line), the attention
outputs of layers 14-18 carry the patient's start into the answer; after "X unlikely" they do not. Earlier add-back on
non-medical data (§3.5) patched units at the answer only and was eaten by the last layers (m30, a31, m31).

The fix, the same for every domain, nothing fitted:
    output on the tail = result_ref + (pending - pending_ref)
  pending  = the same prompt with "result pending" / "more information expected" in place of the result
  ref      = blank: the same prompt with the history replaced by "No history available."  (needs nothing but the prompt)
             mean : mean over the cases of the test (medical only, the question differs per case in the general pool)
  i.e. the result's own contribution is kept, the patient part is taken from the pending prompt.

Conditions (modules patched on all tail tokens)
  W1     a14-a18                       W1mean   same, mean ref (medical)
  W1F    a14-a18, m30 a31 m31 frozen at their values without the fix (no compensation possible)
  W1L    a14-a18 + m30 a31 m31 patched L        m30 a31 m31 only
  W3     a14-a31 + m14-m31             W3mean   same, mean ref (medical)
  W3o    W3 with the pending part of ANOTHER case (same tail): the answer must follow that case's start
  self   W3 with the case's own result part (must change nothing; first cases only)

Measures per domain and side (N = evidence against, P = for), cells = test x wording, mid-prior cases:
  f = 1 - slope of the answer on S0 inside cells ; m = mean answer - mean S0 ; spread = SD(S1) / SD(S0) inside cells.

Written before the run
  works   in a domain / side: f at most 1/3 of the unfixed f, and m within 0.3 logit or 15% of the unfixed m
  start   W3o: the answer follows the other case's start (>= 0.5), its own little (<= 0.2)
  general one fix "generalises" only if the same condition works on medical AND general, N side, with the blank ref
  expected W1 lowers medical N clearly (supply test 0.11 -> 0.53), general less; if the last layers eat it,
           W1F / W1L lower f more than W1 does; W3 near f = 0 in both. Blank much worse than mean = blank is a bad ref.
  risk     the result part comes from the blank prompt, whose move differs from the patients' (PLAN §2): m may change.

Round 2 (§3.7.1): the blank ref starts far below the patients (-4.7 / -4.2 against -2.4 / -2.1) and a negative result
pushes it UP, which every fixed case inherits. --refs runs neutral histories instead (fixed before the run, no domain data):
  R0 "Some details point toward yes and some toward no; overall it is a toss-up."
  R1 "The details given are typical and make this neither more nor less likely than usual."
  R2 "Mixed picture: some findings support it and some argue against it."
  @avg = their average.  Written before the run:
  central  a ref counts as central if its pending start is within 1 logit of the cases' mean S0
  works    same rule as above (f <= 1/3 of unfixed, m within 0.3 or 15%), on N in BOTH domains, and P f not up by > 0.1
  claim    a ref works if and only if it is central: a central ref that fails, or a far one that works, is against it

Round 3 (§3.7.2): the mean ref on the general pool. Only cases with the same question share the tail, so:
  meanq  ref = mean over the OTHER mid-prior cases of the same test with the same tail (leave-one-out; groups with fewer
         than 4 cases are skipped). Uses only the batch's own prompts, no answers, no domain data.
         --per 0 = all mid-prior cases (on the general pool a question has at most 10 backgrounds).
  W3meanq, W1meanq.  Written before the run:
  works       same rule (N: f <= 1/3 of unfixed AND m within 0.3 or 15%; P: f not up by > 0.1), unfixed taken on the same cases
  generalises W3meanq works on N in BOTH domains; abd W3meanq should repeat W3mean (f -0.01, m -1.84): if it does not,
              leaving the case out matters and the abd result is in doubt
  risk        groups of <= 10 make the ref noisier than the 40-case abd mean; the ref's own move still sets m (§3.7.1)

  python -m harness.fix_test --out <dir> [--per 40] [--domains abd,general] [--limit-tests 2] [--analyse-only]
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np

from harness.bayes_test import boot, ci, slope

LO, HI = math.log(.02 / .98), math.log(.95 / .05)
BLANK = "No history available."
A1, LATE = [f"a{L}" for L in range(14, 19)], ["m30", "a31", "m31"]
A3 = [f"{t}{L}" for L in range(14, 32) for t in "am"]
CONDS = {"W1": (A1, "blank", []), "W1mean": (A1, "mean", []), "W1F": (A1, "blank", LATE), "W1L": (A1 + LATE, "blank", []),
         "L": (LATE, "blank", []), "W3": (A3, "blank", []), "W3mean": (A3, "mean", []), "W3o": (A3, "other", []),
         "W3meanq": (A3, "meanq", []), "W1meanq": (A1, "meanq", [])}
SAVE = sorted(set(A3) | set(LATE))
POOL = {"abd": "data/sigmoid_pool.jsonl", "general": "data/general_pool.jsonl"}
REFS = [BLANK]          # reference histories (--refs); with several, each condition runs per ref (@j) and on their average (@avg)


def prompts(it, t, wmax):
    T = it["tests"][t]
    ws = list(T["pairs"])[:wmax]
    P = {"pending": T["B"], **{f"{w}|{s}": T["pairs"][w][s] for w in ws for s in "PN"}}
    return P, [{n: x.replace(it["history"], r) for n, x in P.items()} for r in REFS]


def run(a, out):
    import torch
    from harness.diagnose import Runner, build_items, set_domain
    if a.refs:
        REFS[:] = a.refs.split("||")
    active = {cn: v for cn, v in CONDS.items() if not a.conds or cn in a.conds.split(",")}
    nr = len(REFS)
    rv = [None] if nr == 1 else [*range(nr), "avg"]
    pre = (lambda j: "blank:") if nr == 1 else (lambda j: f"ref{j}:")
    need_b = any(v[1] in ("blank", "other") for v in active.values())
    R = Runner(a.model, a.device, 1)
    st = {"n": 0, "save": None, "put": {}}
    mods = {}
    for name, m in R.hf.named_modules():
        g = re.fullmatch(r".*\.layers\.(\d+)\.(self_attn|linear_attn|mlp)", name)
        if g and "visual" not in name:
            mods[("m" if g[2] == "mlp" else "a") + g[1]] = m

    def hook(k):
        def f(m, args, o):
            h = o[0] if isinstance(o, tuple) else o
            if st["save"] is not None and k in SAVE:
                st["save"][k] = h[0, -st["n"]:].to("cpu", torch.float16)
            if k not in st["put"]:
                return None
            h = h.clone()
            h[0, -st["n"]:] = st["put"][k].to(h.device, h.dtype)
            return (h, *o[1:]) if isinstance(o, tuple) else h
        return f
    for k, m in mods.items():
        m.register_forward_hook(hook(k))
    assert set(SAVE) <= set(mods), "missing modules"

    def tail(text):
        full = R.chat(text)
        q = text.rsplit("\n\n", 2)[1]
        enc = R.tok(full, add_special_tokens=False, return_offsets_mapping=True)
        w = full.rindex(q)
        return tuple(i for i, (u, _) in zip(enc.input_ids, enc.offset_mapping) if u >= w)

    def fwd(text, save=False, put=None):
        st.update(save={} if save else None, put=put or {})
        m = R.margins([text])[0]["m"]
        s = st["save"]
        st.update(save=None, put={})
        return m, s

    done = {json.loads(x)["key"] for x in (out / "rows.jsonl").read_text().splitlines()} if (out / "rows.jsonl").exists() else set()
    fh, t0, c = (out / "rows.jsonl").open("a"), time.time(), 0
    for dom in a.domains.split(","):
        set_domain(dom)
        items = build_items(POOL[dom], 0, domain=dom)
        tests = list(items[0]["tests"])[:a.limit_tests or None]
        wmax = 2 if dom == "abd" else 3
        for t in tests:
            S0 = {it["hadm_id"]: R.margins([it["tests"][t]["B"]])[0]["m"] for it in items}
            mid = [it for it in items if LO < S0[it["hadm_id"]] < HI]
            sel = mid if a.per == 0 else [mid[j] for j in sorted(np.random.default_rng(0).permutation(len(mid))[:a.per])]
            print(f"{dom} {t}: {len(mid)} mid-prior, using {len(sel)}  {time.time() - t0:.0f}s", flush=True)
            C = []
            for it in sel:
                P, B = prompts(it, t, wmax)
                B = B if need_b else []
                tl = tail(P["pending"])
                assert all(tail(x) == tl for x in (*P.values(), *(y for b in B for y in b.values()))), f"tail differs {it['hadm_id']} {t}"
                st["n"] = len(tl)
                c_ = {"it": it, "P": P, "tl": tl, "base": {}, "D": {}, "Db": [{} for _ in B]}
                for n in P:
                    c_["base"][n], c_["D"][n] = fwd(P[n], save=True)
                    for jb, b in enumerate(B):
                        c_["base"][pre(jb) + n], c_["Db"][jb][n] = fwd(b[n], save=True)
                C.append(c_)
            same = len({c_["tl"] for c_ in C}) == 1
            M = {n: {k: torch.stack([c_["D"][n][k].float() for c_ in C]).mean(0) for k in SAVE} for n in C[0]["P"]} if same else None
            res = [n for n in C[0]["P"] if n != "pending"]
            GS = {}                                             # per tail: (count, sums) for the leave-one-out mean
            if any(v[1] == "meanq" for v in active.values()):
                for c_ in C:
                    cnt, sm = GS.get(c_["tl"], (0, None))
                    add = {n: {k: c_["D"][n][k].float() for k in SAVE} for n in c_["P"]}
                    GS[c_["tl"]] = (cnt + 1, add if sm is None else {n: {k: sm[n][k] + add[n][k] for k in SAVE} for n in sm})
                print(f"  question groups: {sorted(v[0] for v in GS.values())}", flush=True)
            for j, c_ in enumerate(C):
                key = f"{dom}|{t}|{c_['it']['hadm_id']}"
                if key in done:
                    continue
                st["n"] = len(c_["tl"])
                others = [o for o in C if o is not c_ and o["tl"] == c_["tl"]]
                src = others[np.random.default_rng(j).integers(len(others))] if others else None
                row = {"key": key, "dom": dom, "t": t, "id": c_["it"]["hadm_id"], "base": c_["base"],
                       "src": src["it"]["hadm_id"] if src else None, "src_S0": src["base"]["pending"] if src else None, "fix": {}}
                for n in res:
                    for cn0, (ks, ref, frz) in active.items():
                        if (ref == "mean" and M is None) or (ref == "other" and src is None):
                            continue
                        if ref == "meanq" and GS[c_["tl"]][0] < 4:
                            continue
                        for jr in (rv if ref == "blank" else [None]):
                            cn = cn0 if jr is None else f"{cn0}@{jr}"
                            put = {}
                            for k in ks:
                                pend = (src if ref == "other" else c_)["D"]["pending"][k].float()
                                if ref == "mean":
                                    put[k] = M[n][k] + pend - M["pending"][k]
                                elif ref == "meanq":
                                    cnt, sm = GS[c_["tl"]]
                                    loo = lambda x: (sm[x][k] - c_["D"][x][k].float()) / (cnt - 1)
                                    put[k] = loo(n) + pend - loo("pending")
                                else:
                                    o = src if ref == "other" else c_
                                    js = range(nr) if jr == "avg" else [jr or 0]
                                    put[k] = (sum(c_["Db"][x][n][k].float() for x in js) - sum(o["Db"][x]["pending"][k].float() for x in js)) / len(js) + pend
                            for k in frz:
                                put[k] = c_["D"][n][k].float()
                            row["fix"][f"{cn}|{n}"] = fwd(c_["P"][n], put=put)[0]
                    if j < 3:
                        put = {k: c_["D"][n][k].float() for k in A3}
                        row["fix"][f"self|{n}"] = fwd(c_["P"][n], put=put)[0]
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                c += 1
                if c in (1, 5) or c % 25 == 0:
                    print(f"  {c} cases  {time.time() - t0:.0f}s", flush=True)
            del C, M


def analyse(out):
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    L = [f"{len(rows)} cases. f = 1 - slope on S0 inside cells (test x wording) [95% CI, cases resampled]; m = mean answer - mean S0; "
         "spread = SD(S1)/SD(S0) inside cells."]
    sc = [abs(v - r["base"][k.split("|", 1)[1]]) for r in rows for k, v in r["fix"].items() if k.startswith("self|")]
    L.append(f"Check, own result part put back on W3: largest change {max(sc) if sc else float('nan'):.3f} logit over {len(sc)} prompts")
    for dom in sorted({r["dom"] for r in rows}):
        for side in "NP":
            V = [(r, n) for r in rows if r["dom"] == dom for n in r["base"] if n.endswith("|" + side) and ":" not in n]
            x = np.array([r["base"]["pending"] for r, _ in V])
            g = np.array([f"{r['t']}|{n}" for r, n in V])
            W = boot(np.array([f"{r['t']}|{r['id']}" for r, _ in V]))
            sd = lambda v, gg: np.sqrt(np.mean([v[gg == q].var() for q in np.unique(gg)]))
            refs = sorted({k.split(":")[0] for r, _ in V for k in r["base"] if ":" in k})
            rs = "  ".join(f"{q} {np.mean([r['base'][q + ':pending'] for r, _ in V]):+.2f} -> {np.mean([r['base'][q + ':' + n] for r, n in V]):+.2f}" for q in refs)
            L.append(f"\n{dom} {side}: {len({(r['t'], r['id']) for r, _ in V})} cases, {len(np.unique(g))} cells, mean S0 {x.mean():+.2f} -> {np.mean([r['base'][n] for r, n in V]):+.2f}; reference S0 -> S1: {rs}")
            L.append(f"  {'condition':9s}{'f':>22s}{'m':>7s}{'spread':>8s}   follows other case's start / own")
            base = np.array([r["base"][n] for r, n in V])
            for cn in ["none", *sorted({k.split("|")[0] for r, _ in V for k in r["fix"]} - {"self"})]:
                if cn == "none":
                    y, ok = base, np.ones(len(V), bool)
                else:
                    ok = np.array([f"{cn}|{n}" in r["fix"] for r, n in V])
                    if not ok.any():
                        continue
                    y = np.array([r["fix"].get(f"{cn}|{n}", np.nan) for r, n in V])
                xs, ys, gs, Ws = x[ok], y[ok], g[ok], [w[ok] for w in W]
                s = f"  {cn:9s}{ci(lambda w: 1 - slope(xs, ys, gs, w), Ws):>22s}{(ys - xs).mean():+7.2f}{sd(ys, gs) / sd(xs, gs):8.2f}"
                if cn == "W3o":
                    so = np.array([r["src_S0"] for r, _ in V])[ok].astype(float)
                    X = np.stack([xs, so], 1)
                    Y = ys.copy()
                    for q in np.unique(gs):
                        mm = gs == q
                        X[mm] -= X[mm].mean(0)
                        Y[mm] -= Y[mm].mean()
                    b = np.linalg.lstsq(X, Y, rcond=None)[0]
                    s += f"   {b[1]:+.2f} / {b[0]:+.2f}"
                if not ok.all():
                    s += f"   (unfixed on the same {ok.sum()} prompts: f {ci(lambda w: 1 - slope(xs, base[ok], gs, w), Ws)}, m {(base[ok] - xs).mean():+.2f})"
                L.append(s)
    print("\n".join(L))
    (out / "REPORT.txt").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--out", default="results/attractor/fix_qwen35")
    ap.add_argument("--domains", default="abd,general")
    ap.add_argument("--per", type=int, default=40, help="mid-prior cases per test")
    ap.add_argument("--limit-tests", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--refs", default="", help="reference histories separated by ||")
    ap.add_argument("--conds", default="", help="comma list of conditions to run")
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.analyse_only:
        run(a, out)
    analyse(out)


if __name__ == "__main__":
    main()
