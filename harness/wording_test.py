"""Qwen3.5-9B: across many wordings of the result, does k follow how much of the start the tail writes in the READ
format? (PLAN_attractor §3.6.15)

§3.6.13-3.6.14: on the tail (from the full stop of the result line to the answer template) the start is written into v of
layers 14,16,17,18. Under "X is likely" it is written along direction A, which is what later tokens read (removing it:
k 0.59 -> 0.18; moving it off A: 0.01). Under "X is unlikely" the same amount is written along a nearly perpendicular
direction B. If this is the mechanism and not a quirk of one sentence pair, it should recur across wordings.

Per wording w (13 result lines, same tail tokens after the line): k_w = slope of the answer on S0 within disease; in v,
the start vector b_w (regression of the patient part on S0, per layer and tail slot, within disease), estimated on two
halves of the patients so that noise does not inflate products:
  onA_w  = <b_w, b_ref> / <b_ref, b_ref>   (other half for each; ref = "likely" = A; also ref = pending)  amount along A
  amt_w  = sqrt(<b_w(half 1), b_w(half 2)>)                                                             total amount
  cos_w  = corrected cosine with the ref
Written before the run
  main     across the wordings other than the ref, corr(k, onA) >= 0.7 and corr(k, onA) > corr(k, amt)
  against  corr(k, onA) < 0.4, or corr(k, amt) >= corr(k, onA): the format idea does not generalise beyond the pair
  note     with ~12 wordings a correlation is rough; Spearman is reported next to Pearson; no CI claims

  python -m harness.wording_test --out <dir> [--per 50] [--limit 3]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from harness.origin_test import line_text, pick
from harness.scope_test import ASK, CT, PENDING, history, prompt

LIN = (14, 16, 17, 18)
ORGAN = {"appendicitis": ("appendix", "The appendix is enlarged and inflamed."),
         "diverticulitis": ("sigmoid colon", "The sigmoid colon is thickened and inflamed."),
         "cholecystitis": ("gallbladder", "The gallbladder is thickened and inflamed."),
         "pancreatitis": ("pancreas", "The pancreas is swollen and inflamed.")}


def wordings(q):
    n, (o, abn) = ASK[q], ORGAN[q]
    N = n[0].upper() + n[1:]
    return {"pending": PENDING,
            "likely": line_text(q, "own_yes"),
            "unlikely": line_text(q, "own_no"),
            "other_unlikely": line_text(q, "other_no"),
            "negative": f"{CT} impression: Negative for {n}.",
            "no_evidence": f"{CT} impression: No evidence of {n}.",
            "ruled_out": f"{CT} impression: {N} is ruled out.",
            "rev_unlikely": f"{CT} impression: Unlikely to be {n}.",
            "organ_normal": f"{CT} impression: The {o} is normal.",
            "positive": f"{CT} impression: Positive for {n}.",
            "consistent": f"{CT} impression: Findings consistent with {n}.",
            "organ_abnormal": f"{CT} impression: {abn}",
            "cannot_exclude": f"{CT} impression: {N} cannot be excluded.",
            "possible": f"{CT} impression: {N} is possible."}


def run(a, items, out):
    import re
    import torch
    import transformers.models.qwen3_5.modeling_qwen3_5 as M
    from harness.diagnose import Runner
    R = Runner(a.model, a.device, 1)
    obs = pick(json.loads(Path(a.margins).read_text()), a.per)
    if a.limit:
        obs = [o for q in ASK for o in [x for x in obs if x[0] == q][:a.limit]]
    st = {"save": None, "tail": [], "L": None}
    orig = M.torch_chunk_gated_delta_rule

    def delta(query, key, value, *args, **kw):
        if st["L"] is not None and st["save"] is not None:
            st["save"][st["L"]] = value[0, st["tail"]].flatten(1).to("cpu", torch.float16)
        return orig(query, key, value, *args, **kw)
    M.torch_chunk_gated_delta_rule = delta

    def lin_pre(L):
        def f(m, args, kw):
            st["L"] = L
        return f

    def lin_post(m, args, o):
        st["L"] = None
    for name, m in R.hf.named_modules():
        g = re.fullmatch(r".*\.layers\.(\d+)\.linear_attn", name)
        if g and "visual" not in name and int(g[1]) in LIN:
            m.register_forward_pre_hook(lin_pre(int(g[1])), with_kwargs=True)
            m.register_forward_hook(lin_post)

    def tail_of(text, line):
        full = R.chat(text)
        enc = R.tok(full, add_special_tokens=False, return_offsets_mapping=True)
        l0 = full.rindex(line)
        e = l0 + len(line) - 1                                   # the final character of the line ('.')
        assert full[e] == "."
        tail = [j for j, (u, _) in enumerate(enc.offset_mapping) if u >= e]
        return tail, tuple(enc.input_ids[j] for j in tail)
    t0 = time.time()
    names = list(wordings("appendicitis"))
    M_, Vs, meta, dropped = {}, {w: [] for w in names}, [], set()
    for c, (q, i) in enumerate(obs):
        h = history(items[i]["tests"]["ct_appendix"]["B"])
        Wd = wordings(q)
        ref_ids = None
        row = {"q": q, "i": i, "m": {}}
        for w in names:
            T = prompt(h, Wd[w], q)
            tail, ids = tail_of(T, Wd[w])
            if ref_ids is None:
                ref_ids = ids
            if ids != ref_ids:
                dropped.add(w)
                row["m"][w] = None
                continue
            st.update(save={}, tail=tail, L=None)
            row["m"][w] = R.margins([T])[0]["m"]
            Vs[w].append(torch.stack([st["save"][L] for L in LIN]))   # layers x tail x 4096
            st.update(save=None)
        meta.append(row)
        if c in (0, 4) or (c + 1) % 25 == 0:
            s = time.time() - t0
            print(f"{c + 1}/{len(obs)}  {s:.0f}s  (total about {s / (c + 1) * len(obs) / 60:.0f} min)", flush=True)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in meta))
    if dropped:
        print(f"dropped (tail tokens differ from the pending line): {sorted(dropped)}", flush=True)
    # ---- start vectors on two halves, within disease, concatenated over diseases and layers
    keep = [w for w in names if w not in dropped]
    g = np.array([r["q"] for r in meta])
    s0 = np.array([r["m"]["pending"] for r in meta])
    half = np.zeros(len(meta), int)
    for q in ASK:
        idx = np.where(g == q)[0]
        half[idx[np.argsort(s0[idx])]] = np.arange(len(idx)) % 2
    B = {}
    for w in keep:
        X = Vs[w]
        parts = {0: [], 1: []}
        for q in ASK:
            idx = np.where(g == q)[0]
            Z = torch.stack([X[k] for k in idx]).float()                       # n x layers x tail x D
            for hh in (0, 1):
                sel = idx[half[idx] == hh]
                loc = [list(idx).index(k) for k in sel]
                Zh = Z[loc] - Z[loc].mean(0)
                y = torch.tensor(s0[sel] - s0[sel].mean(), dtype=torch.float32)
                parts[hh].append((torch.einsum("n,nltd->ltd", y, Zh) / (y @ y)).flatten())
        B[w] = [torch.cat(parts[hh]).double() for hh in (0, 1)]
    torch.save(B, out / "startvec.pt")


def analyse(out, refs=("likely", "pending")):
    import torch
    rows = [json.loads(v) for v in (out / "rows.jsonl").read_text().splitlines()]
    B = torch.load(out / "startvec.pt", weights_only=False)
    keep = list(B)
    g = np.array([r["q"] for r in rows])
    s0 = np.array([r["m"]["pending"] for r in rows])

    def kfit(w, idx):
        x, y = s0[idx].copy(), np.array([rows[k]["m"][w] for k in idx], float)
        for q in ASK:
            m = g[idx] == q
            x[m] -= x[m].mean()
            y[m] -= y[m].mean()
        return (x * y).sum() / (x * x).sum()
    rng = np.random.default_rng(0)
    pid = np.arange(len(rows))
    K = {}
    for w in keep:
        b = [kfit(w, pid)] + [kfit(w, rng.choice(pid, len(pid))) for _ in range(300)]
        K[w] = (b[0], np.percentile(b[1:], 2.5), np.percentile(b[1:], 97.5))
    ip = lambda x, y: float(x @ y)
    L = [f"{len(rows)} patient-questions, {len(keep)} wordings. k = slope of the answer on S0 within disease [95% CI]. "
         "Start vector in v on the tail (layers 14,16,17,18), two halves."]
    for ref in refs:
        if ref not in B:
            continue
        rr = ip(B[ref][0], B[ref][1])
        L.append(f"\nreference = {ref}: onA = amount along the reference direction (1 = as much as the reference itself; "
                 f"reference split-half product {rr:.3g})")
        L.append(f"  {'wording':16s}{'k':>24s}{'onA':>8s}{'amt':>10s}{'cos (corrected)':>18s}")
        tab = []
        for w in keep:
            on = np.mean([ip(B[w][a_], B[ref][1 - a_]) for a_ in (0, 1)]) / rr
            aw = ip(B[w][0], B[w][1])
            amt = np.sqrt(max(aw, 0))
            cs = np.mean([ip(B[w][a_], B[ref][1 - a_]) for a_ in (0, 1)]) / np.sqrt(max(aw, 1e-30) * rr) if aw > 0 else np.nan
            tab.append((w, K[w][0], on, amt, cs))
            L.append(f"  {w:16s}{f'{K[w][0]:+.2f} [{K[w][1]:+.2f},{K[w][2]:+.2f}]':>24s}{on:8.2f}{amt:10.3g}{cs:18.2f}")
        T = [t for t in tab if t[0] not in ("likely", "pending", ref)]
        k_, on_, amt_, cs_ = (np.array([t[j] for t in T]) for j in (1, 2, 3, 4))
        rk = lambda x: np.argsort(np.argsort(x))
        pc = lambda x, y: np.corrcoef(x, y)[0, 1]
        L.append(f"  across {len(T)} wordings (refs excluded): corr(k, onA) {pc(k_, on_):+.2f} (Spearman {pc(rk(k_), rk(on_)):+.2f});  "
                 f"corr(k, amt) {pc(k_, amt_):+.2f} (Spearman {pc(rk(k_), rk(amt_)):+.2f});  corr(k, cos) {pc(k_, cs_):+.2f}")
    print("\n".join(L))
    (out / "REPORT.txt").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--margins", default="results/attractor/scope_qwen35/margins.json")
    ap.add_argument("--out", default="results/attractor/wording_qwen35")
    ap.add_argument("--pool", default="data/sigmoid_pool.jsonl")
    ap.add_argument("--per", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0)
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
