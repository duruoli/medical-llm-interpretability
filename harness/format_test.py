"""Qwen3.5-9B: is the FORMAT of the start in the tail's writes (v) the reason it is not read under "unlikely"? (PLAN §3.6.14)

§3.6.13: on the tail (full stop .. answer template) the start is written into v of layers 14,16,17,18 in the same amount
under "likely" and "unlikely", but along nearly perpendicular directions (corrected cosine 0.03-0.05). Only the
"likely" copy is read later (§3.6.12).

Here v itself is edited, additively, at every tail token of the four layers (the edit is computed from unedited runs).
  b_l, b_u = the start direction in v under "likely" / "unlikely" (regression of the patient part on S0; per layer and
             tail slot, slots shared by all diseases pooled; fitted on the other half of the patients)
  s_hat    = the start read out of the patient's OWN "unlikely" v (ridge, other half)
In "unlikely":
  fmt_oracle  v + (b_l - b_u) * true S0 (centred)     the start moved from B to A, upper bound
  fmt_hat     v + (b_l - b_u) * s_hat                  only what the unlikely v holds, moved to the "likely" format
  fmt_other   v + (b_l - b_u) * s_hat of another patient   the answer must follow that patient
  add_hat     v + b_l * s_hat                          add the A copy, keep the B copy
  rm_u        v - b_u * s_hat                          remove the B copy only (should change little)
  fmt_rand    v + random directions of the same size   must do nothing
  self        own v put back                           must change nothing
In "likely":
  rm_l        v - b_l * true S0                        is A what is read? k must fall
  fmt_rev     v + (b_u - b_l) * true S0                the start moved from A to B: k must fall

Written before the run (k: likely 0.59, unlikely 0.11)
  valid    rm_l lowers k in "likely" by >= 0.2 (A is read); otherwise A is not what is read: report and stop
  format   fmt_hat raises k in "unlikely" by >= 0.2 AND >= half of fmt_oracle; fmt_other follows the other patient
           (>= 0.2); fmt_rand raises k < 0.1; fmt_rev lowers k in "likely" by >= 0.2
  not      fmt_oracle raises k < 0.1 while rm_l is valid -> the format is not enough; something after v also differs
  between  report the numbers, no label

Round 2 (--round 2, §3.6.15b): moving the start to A only raised k to 0.24-0.30. What else differs under "unlikely"?
§3.6.11 pointed at the output gate z (same-patient swap 0.31) and the keys / decay / write strength (k,g,beta). Here these
are taken from the MEAN of the other patients' "likely" lines (leave-one-out), so they carry no patient information; the
only patient information added is the patient's own start moved to A (fmt, as fmt_hat above).
  in "unlikely": fmt, Km (k,g,beta), Zm (gate), fmt+Km, fmt+Zm, Km+Zm, fmt+Km+Zm
  in "likely":   KZu = k,g,beta and z from the mean of the other patients' "unlikely" lines (k must fall if they matter)
Written before the run
  explained  fmt+Km+Zm reaches k >= 0.45 (three quarters of the way from 0.11 to 0.59)
  joint      no pair reaches 0.45 but the triple does: the three act together
  missing    the triple stays below 0.30: something else differs (layer 15, MLPs, later layers); report
  context    Km+Zm without fmt raising k by >= 0.2 would mean the gate/keys alone, with B left in place, let the start through

  python -m harness.format_test --out <dir> [--per 25] [--limit 4] [--round 2]
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from harness.notebook_test import ridge_cv
from harness.origin_test import line_text, pick
from harness.scope_test import ASK, history, prompt

LIN = (14, 16, 17, 18)
SEGS = ("hdr", "rpre", "rname", "ris", "verdict", "dot", "qpre", "qname", "qpost", "tmpl")
TAIL = SEGS[5:]
LINE = {"yes": "own_yes", "no": "own_no"}
CONDS = {"no": ["none", "self", "fmt_oracle", "fmt_hat", "fmt_other", "add_hat", "rm_u", "fmt_rand"],
         "yes": ["none", "rm_l", "fmt_rev"]}
CONDS2 = {"no": ["none", "self", "fmt", "Km", "Zm", "fmt+Km", "fmt+Zm", "Km+Zm", "fmt+Km+Zm"], "yes": ["none", "KZu"]}
NBOOT = 500


def run(a, items, out):
    import torch
    import transformers.models.qwen3_5.modeling_qwen3_5 as M
    from harness.diagnose import Runner
    R = Runner(a.model, a.device, 1)
    obs = pick(json.loads(Path(a.margins).read_text()), a.per)
    if a.limit:
        obs = [o for q in ASK for o in [x for x in obs if x[0] == q][:a.limit]]
    if a.round == 2:
        CONDS.clear()
        CONDS.update(CONDS2)
    st = {"save": None, "tail": [], "L": None, "add": None, "put": None, "kp": None, "zp": None}
    orig = M.torch_chunk_gated_delta_rule

    def delta(query, key, value, *args, **kw):
        L = st["L"]
        if L is not None:
            if st["save"] is not None:
                st["save"][L] = value[0, st["tail"]].float().flatten(1).cpu()
                if a.round == 2:
                    st["save"]["k", L] = key[0, st["tail"]].float().cpu()
                    st["save"]["g", L] = kw["g"][0, st["tail"]].float().cpu()
                    st["save"]["b", L] = kw["beta"][0, st["tail"]].float().cpu()
            if st["kp"] is not None:
                key = key.clone()
                key[0, st["tail"]] = st["kp"]["k", L].to(key.device, key.dtype)
                g_, b_ = kw["g"].clone(), kw["beta"].clone()
                g_[0, st["tail"]] = st["kp"]["g", L].to(g_.device, g_.dtype)
                b_[0, st["tail"]] = st["kp"]["b", L].to(b_.device, b_.dtype)
                kw = {**kw, "g": g_, "beta": b_}
            if st["add"] is not None or st["put"] is not None:
                value = value.clone()
                sh = value[0, st["tail"]].shape
                if st["put"] is not None:
                    value[0, st["tail"]] = st["put"][L].view(sh).to(value.device, value.dtype)
                else:
                    value[0, st["tail"]] = (value[0, st["tail"]].float() + st["add"][L].view(sh).to(value.device)).to(value.dtype)
        return orig(query, key, value, *args, **kw)
    M.torch_chunk_gated_delta_rule = delta

    def lin_pre(L):
        def f(m, args, kw):
            st["L"] = L
        return f

    def lin_post(m, args, o):
        st["L"] = None
    def norm_pre(L, nh):
        def f(m, args):
            x, z = args
            T = x.shape[0] // nh
            zv = z.view(T, nh, -1)
            if st["save"] is not None and a.round == 2:
                st["save"]["z", L] = zv[st["tail"]].float().cpu()
            if st["zp"] is not None:
                zv = zv.clone()
                zv[st["tail"]] = st["zp"][L].to(zv.device, zv.dtype)
                return x, zv.reshape(z.shape)
            return None
        return f
    hooked = set()
    for name, m in R.hf.named_modules():
        g = re.fullmatch(r".*\.layers\.(\d+)\.linear_attn", name)
        if g and "visual" not in name and int(g[1]) in LIN:
            m.register_forward_pre_hook(lin_pre(int(g[1])), with_kwargs=True)
            m.register_forward_hook(lin_post)
            m.norm.register_forward_pre_hook(norm_pre(int(g[1]), m.num_v_heads))
            hooked.add(int(g[1]))
    assert hooked == set(LIN), hooked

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
        lab = [next((nm for nm, b in reversed(bounds) if u >= b), None) for u, _ in enc.offset_mapping]
        tail = [j for j, x in enumerate(lab) if x in TAIL]
        cnt, slots = {}, []
        for j in tail:
            sg = lab[j]
            k = cnt.get(sg, 0)
            cnt[sg] = k + 1
            slots.append((q, sg, k) if sg == "qname" else (sg, k))
        return {"tail": tail, "slots": slots}

    def forward(text, S, save=False, add=None, put=None, kp=None, zp=None):
        st.update(save={} if save else None, tail=S["tail"], add=add, put=put, L=None, kp=kp, zp=zp)
        m = R.margins([text])[0]["m"]
        s = st["save"]
        st.update(save=None, add=None, put=None, kp=None, zp=None)
        return m, s

    t0 = time.time()
    P = []
    for q, i in obs:
        h = history(items[i]["tests"]["ct_appendix"]["B"])
        T = {x: prompt(h, line_text(q, x), q) for x in ("pending", *LINE.values())}
        c = {"q": q, "i": i, "T": T, "base": {"pending": R.margins([T["pending"]])[0]["m"]}, "S": {}, "V": {}}
        for v, x in LINE.items():
            c["S"][v] = segs(T[x], q, h)
            c["base"][v], c["V"][v] = forward(T[x], c["S"][v], save=True)
        assert c["S"]["yes"]["slots"] == c["S"]["no"]["slots"], f"layout differs between the lines ({q}, {i})"
        P.append(c)
    print(f"pass 1: {len(P)} patients  {time.time() - t0:.0f}s", flush=True)
    n = len(P)
    g = np.array([c["q"] for c in P])
    s0 = np.array([c["base"]["pending"] for c in P])
    IDX = {q: np.where(g == q)[0] for q in ASK}
    fold = np.zeros(n, int)
    for q, idx in IDX.items():
        fold[idx[np.argsort(s0[idx])]] = np.arange(len(idx)) % 2
    V = {v: [{L: c["V"][v][L].double().numpy() for L in LIN} for c in P] for v in LINE}
    if a.round == 2:
        KS = {v: {q: {key: sum(P[k]["V"][v][key] for k in idx) for key in P[idx[0]]["V"][v] if isinstance(key, tuple)}
                  for q, idx in IDX.items()} for v in LINE}

        def loo(v, j, key):
            q = P[j]["q"]
            return (KS[v][q][key] - P[j]["V"][v][key]) / (len(IDX[q]) - 1)

    def parts(v, tr):
        """patient parts (v minus disease mean over tr) and centred S0, per patient"""
        Z, y = [None] * n, np.zeros(n)
        for q, idx in IDX.items():
            it = idx[tr[idx]]
            mz = {L: np.mean([V[v][k][L] for k in it], 0) for L in LIN}
            my = s0[it].mean()
            for k in idx:
                Z[k] = {L: V[v][k][L] - mz[L] for L in LIN}
                y[k] = s0[k] - my
        return Z, y

    def direction(Z, y, it):
        """start direction per layer and slot, pooling patients that share the slot"""
        num, den = {}, {}
        for k in it:
            for L in LIN:
                for t, sl in enumerate(P[k]["S"]["yes"]["slots"]):
                    num[L, sl] = num.get((L, sl), 0) + y[k] * Z[k][L][t]
                    den[L, sl] = den.get((L, sl), 0) + y[k] ** 2
        return {key: num[key] / den[key] for key in num}
    B = {"yes": [None] * n, "no": [None] * n}
    shat, s0c = np.zeros(n), np.zeros(n)
    for f_ in (0, 1):
        tr, te = fold != f_, fold == f_
        for v in LINE:
            Z, y = parts(v, tr)
            d = direction(Z, y, np.where(tr)[0])
            for k in np.where(te)[0]:
                B[v][k] = {L: np.stack([d[L, sl] for sl in P[k]["S"]["yes"]["slots"]]) for L in LIN}
            if v == "no":
                F = np.stack([np.concatenate([Z[k][L].mean(0) for L in LIN]) for k in range(n)])
                shat[te] = ridge_cv(F[tr], y[tr], F[te])
                s0c[te] = y[te]
    print(f"s_hat from the unlikely v vs S0: corr {np.corrcoef(shat, s0c)[0, 1]:+.2f}", flush=True)
    other = np.arange(n)
    for q, idx in IDX.items():
        other[idx] = np.roll(idx, 1)
    rng = np.random.default_rng(0)
    fh = (out / "rows.jsonl").open("w")
    for j, c in enumerate(P):
        row = {"q": c["q"], "i": c["i"], "s0_other": float(s0[other[j]]), "shat": float(shat[j]), "s0c": float(s0c[j]),
               "base": c["base"], "patch": {}}
        bl, bu = B["yes"][j], B["no"][j]
        for v in LINE:
            for cn in CONDS[v]:
                add = put = kp = zp = None
                if a.round == 2 and cn not in ("none", "self"):
                    parts_ = cn.split("+")
                    src = "no" if cn == "KZu" else "yes"
                    if "fmt" in parts_:
                        add = {L: (bl[L] - bu[L]) * shat[j] for L in LIN}
                    if "Km" in parts_ or cn == "KZu":
                        kp = {(n_, L): loo(src, j, (n_, L)) for n_ in "kgb" for L in LIN}
                    if "Zm" in parts_ or cn == "KZu":
                        zp = {L: loo(src, j, ("z", L)) for L in LIN}
                if cn == "self":
                    put = {L: V[v][j][L] for L in LIN}
                elif cn == "fmt_oracle":
                    add = {L: (bl[L] - bu[L]) * s0c[j] for L in LIN}
                elif cn == "fmt_hat":
                    add = {L: (bl[L] - bu[L]) * shat[j] for L in LIN}
                elif cn == "fmt_other":
                    add = {L: (bl[L] - bu[L]) * shat[other[j]] for L in LIN}
                elif cn == "add_hat":
                    add = {L: bl[L] * shat[j] for L in LIN}
                elif cn == "rm_u":
                    add = {L: -bu[L] * shat[j] for L in LIN}
                elif cn == "fmt_rand":
                    add = {}
                    for L in LIN:
                        r_ = rng.standard_normal(bl[L].shape)
                        r_ *= np.linalg.norm(bl[L] - bu[L], axis=1, keepdims=True) / np.linalg.norm(r_, axis=1, keepdims=True)
                        add[L] = r_ * shat[j]
                elif cn == "rm_l":
                    add = {L: -bl[L] * s0c[j] for L in LIN}
                elif cn == "fmt_rev":
                    add = {L: (bu[L] - bl[L]) * s0c[j] for L in LIN}
                tt = lambda d: None if d is None else {L: torch.tensor(x, dtype=torch.float32) for L, x in d.items()}
                row["patch"][f"{v}|{cn}"] = c["base"][v] if cn == "none" else forward(c["T"][LINE[v]], c["S"][v], add=tt(add), put=tt(put), kp=kp, zp=zp)[0]
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        if j in (0, 2) or (j + 1) % 20 == 0:
            print(f"pass 2: {j + 1}/{n}  {time.time() - t0:.0f}s", flush=True)


def analyse(out):
    rows = [json.loads(v) for v in (out / "rows.jsonl").read_text().splitlines()]
    g, pid = np.array([r["q"] for r in rows]), np.array([r["i"] for r in rows])
    own = np.array([r["base"]["pending"] for r in rows])
    so = np.array([r["s0_other"] for r in rows])
    rng, Pp = np.random.default_rng(0), np.unique(pid)
    W = [np.ones(len(rows))] + [np.bincount(rng.choice(Pp, len(Pp)), minlength=pid.max() + 1)[pid].astype(float)
                                for _ in range(NBOOT)]

    def fit(y, w, two=False):
        A, z = (np.stack([own, so], 1) if two else own[:, None]).astype(float), np.array(y, float)
        for q in np.unique(g):
            m = g == q
            if not w[m].sum():
                continue
            A[m] -= np.average(A[m], axis=0, weights=w[m])
            z[m] -= np.average(z[m], weights=w[m])
        return np.linalg.lstsq(A.T @ (A * w[:, None]), A.T @ (z * w), rcond=None)[0]

    def cell(y, two=False, j=0):
        B = np.array([fit(y, w, two)[j] for w in W])
        return f"{B[0]:+.2f} [{np.percentile(B[1:], 2.5):+.2f},{np.percentile(B[1:], 97.5):+.2f}]"
    L = [f"{len(rows)} patient-questions. k = slope of the answer on S0 within disease [95% CI, patients resampled]; "
         "(move) = mean answer - mean S0. Additive edits of v on the tail tokens, layers 14,16,17,18."]
    chk = max(abs(r["patch"]["no|self"] - r["base"]["no"]) for r in rows)
    L.append(f"Check, own v put back: largest change {chk:.3f} logit")
    sh, sc = np.array([r["shat"] for r in rows]), np.array([r["s0c"] for r in rows])
    L.append(f"s_hat (start read out of the unlikely v, other half) vs centred S0: corr {np.corrcoef(sh, sc)[0, 1]:+.2f}")
    for v, lab in (("yes", "likely"), ("no", "unlikely")):
        y = np.array([r["base"][v] for r in rows])
        L.append(f"  {lab:9s} none        k {cell(y)}  ({(y - own).mean():+.1f})")
        for cn in CONDS[v][1:]:
            if cn == "self":
                continue
            y = np.array([r["patch"][f"{v}|{cn}"] for r in rows])
            s = f"  {lab:9s} {cn:11s} k {cell(y)}  ({(y - own).mean():+.1f})"
            if cn == "fmt_other":
                s += f"   two-start fit: own {cell(y, True, 0)} / other {cell(y, True, 1)}"
            L.append(s)
    print("\n".join(L))
    (out / "REPORT.txt").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--margins", default="results/attractor/scope_qwen35/margins.json")
    ap.add_argument("--out", default="results/attractor/format_qwen35")
    ap.add_argument("--pool", default="data/sigmoid_pool.jsonl")
    ap.add_argument("--per", type=int, default=25)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    if a.round == 2:
        CONDS.clear()
        CONDS.update(CONDS2)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.analyse_only:
        from harness.diagnose import build_items
        run(a, build_items(a.pool, 0), out)
    analyse(out)


if __name__ == "__main__":
    main()
