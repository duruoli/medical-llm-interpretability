"""Qwen3.5-9B: why does the output gate of the tail depend on the verdict? (PLAN_attractor §3.6.16)

§3.6.15: under "X is unlikely" the start reaches the answer (k 0.52, "likely" 0.59) only if BOTH its format in v is moved
to A (the "likely" format) AND the output gate z of layers 14,16,17,18 on the tail is taken from the "likely" line
(leave-one-out mean of other patients: no patient information). Here: what does the gate hold back, where does its
verdict dependence come from, and is it the same switch that picks the format?

Gate space: the linear-attention readout x is RMS-normed per head, times the norm weight, times g = silu(z). All gate
edits below replace g on the tail tokens directly (forward hook on the norm), so "Gm" equals §3.6.15's Zm.
  g_u, g_l   = the patient's own gates under "unlikely" / "likely";  gm = leave-one-out mean of other patients' g_l
  s2[c]      = how strongly the start sits in channel c of the normed readout under "likely" (split-half product of
               the slope on S0, summed over tail tokens, within disease)
  start set  = top 25% channels per layer by s2, estimated on the OTHER fold of patients (cross-fit)

Step 1  filter or volume knob?
  measured   corr over channels of (mean g_l - mean g_u) with s2, against within-layer permutations
  causal, in "unlikely" (with and without fmt = the patient's start moved from B to A in v, as §3.6.15):
    Gm      g = gm                                (repeat of Zm: expect ~0.31, fmt+Gm ~0.52)
    Gstart  g = gm on the start set, g_u elsewhere
    Grest   g = g_u on the start set, gm elsewhere
    Guni    g = g_u * (mean gm / mean g_u) per layer and token: the same overall opening, spread evenly
Step 2  where does the verdict reach the tail?   p = position of the tail's gate between g_u (0) and g_l (1)
    res<L>  in "unlikely", the tail's residual at the input of layer L (0..14) replaced by the patient's own "likely"
            residual (res0 = same tokens, must do nothing)
    ko_full the tail cannot attend to the verdict words in the full-attention layers before 14 (3, 7, 11)
    ko_lin  the verdict words write nothing (beta = 0) into the linear-attention memory of layers 0-13
            (caveat: the short convolution still passes the verdict tokens to the first 3 tail tokens)
    ko_both both; done in both lines, so the gap left = p(likely, ko) - p(unlikely, ko)
Step 3  one switch for gate AND format?
    d<L>    tail residual at the input of layer L (4, 8, 12, 14) + leave-one-out mean of (likely - unlikely) residual
            (no patient information); in "likely" the same is subtracted
    rand<L> a random direction of the same size per token (control)
    onA     amount of the start along A in v (as §3.6.15: two halves, 1 = as much as "likely"; "unlikely" ~0)

Written before the run (k: likely 0.59, unlikely 0.11, fmt 0.24, Zm 0.31, fmt+Zm 0.52)
  check     self (own gate put back) and res0 change < 0.05 logit; Gm within 0.05 of 0.31, fmt+Gm within 0.05 of 0.52
  filter    corr(dg, s2) >= 0.3 and above the permutation 97.5%; AND fmt+Gstart >= fmt + 2/3 of (fmt+Gm - fmt)
            (>= 0.43) while fmt+Grest <= fmt + 1/3 (<= 0.33)
  volume    fmt+Guni >= 0.43: the gate just closes overall; "closes harder on the start" is withdrawn
  source    a single res<L> with p >= 0.5 -> report the first such L (localised); none -> built up gradually
            ko_both leaves a gap <= 0.5 -> the verdict reaches the gate mainly by direct reading of the verdict words
  switch    d14 in "unlikely": p >= 0.5 AND onA >= 0.5 AND k >= 0.35, and in "likely" k <= 0.30 -> one switch
            p >= 0.5 but onA < 0.25 -> gate and format are set separately
            rand<L> must move k by < 0.1; d4, d8, d12 reported without labels

  python -m harness.gate_test --out <dir> [--per 50] [--limit 4]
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
FULL_EARLY = (3, 7, 11)
RES = tuple(range(15))
DRES = (4, 8, 12, 14)
SEGS = ("hdr", "rpre", "rname", "ris", "verdict", "dot", "qpre", "qname", "qpost", "tmpl")
TAIL = SEGS[5:]
LINE = {"yes": "own_yes", "no": "own_no"}
GATE = ["Gm", "Guni", "Gstart", "Grest", "fmt", "fmt+Gm", "fmt+Guni", "fmt+Gstart", "fmt+Grest"]
KO = ["ko_full", "ko_lin", "ko_both"]
CONDS = {"no": ["none", "self"] + GATE + [f"res{L}" for L in RES] + KO + [f"d{L}" for L in DRES] + [f"rand{L}" for L in DRES],
         "yes": ["none"] + KO + [f"d{L}" for L in DRES]}
VSAVE = ("res", "ko", "d", "rand")
TOP = 0.25
NBOOT = 500


def run(a, items, out):
    import torch
    import torch.nn.functional as F
    import transformers.models.qwen3_5.modeling_qwen3_5 as M
    from harness.diagnose import Runner
    R = Runner(a.model, a.device, 1)
    cfg = getattr(R.hf.config, "text_config", R.hf.config)
    impl = getattr(cfg, "_attn_implementation", None) or getattr(R.hf.config, "_attn_implementation", None)
    print("attention implementation:", impl, flush=True)
    assert impl in ("sdpa", "eager"), impl
    obs = pick(json.loads(Path(a.margins).read_text()), a.per)
    if a.limit:
        obs = [o for q in ASK for o in [x for x in obs if x[0] == q][:a.limit]]
    st = {"save": None, "want": set(), "tail": [], "verdict": [], "L": None, "vadd": None, "gput": None,
          "rput": None, "radd": None, "ko_full": False, "ko_lin": False}
    orig = M.torch_chunk_gated_delta_rule

    def delta(query, key, value, *args, **kw):
        L = st["L"]
        if L is not None:
            if st["ko_lin"] and L < 14 and st["verdict"]:
                b_ = kw["beta"].clone()
                b_[0, st["verdict"]] = 0
                kw = {**kw, "beta": b_}
            if L in LIN:
                if st["vadd"] is not None:
                    value = value.clone()
                    sh = value[0, st["tail"]].shape
                    value[0, st["tail"]] = (value[0, st["tail"]].float() + st["vadd"][L].view(sh).to(value.device)).to(value.dtype)
                if st["save"] is not None and "v" in st["want"]:
                    st["save"]["v", L] = value[0, st["tail"]].flatten(1).to("cpu", torch.float16)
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
            if st["save"] is not None:
                st["save"]["z", L] = z.view(T, nh, -1)[st["tail"]].float().cpu()
                if "x" in st["want"]:
                    st["save"]["x", L] = x.view(T, nh, -1)[st["tail"]].to("cpu", torch.float16)
        return f

    def norm_post(L, nh):
        def f(m, args, o):
            if st["gput"] is None:
                return None
            x = args[0]
            T = x.shape[0] // nh
            xv = x.view(T, nh, -1)[st["tail"]].float()
            xh = xv * torch.rsqrt(xv.pow(2).mean(-1, keepdim=True) + m.variance_epsilon)
            xh = (m.weight * xh.to(x.dtype)).float()
            ov = o.view(T, nh, -1).clone()
            ov[st["tail"]] = (xh * st["gput"][L].to(xh.device)).to(o.dtype)
            return ov.reshape(o.shape)
        return f

    def dec_pre(L):
        def f(m, args, kw):
            h = args[0] if args else kw["hidden_states"]
            if st["save"] is not None and "r" in st["want"]:
                st["save"]["r", L] = h[0, st["tail"]].cpu()                  # model dtype: put back exactly
            ch = False
            if st["rput"] is not None and st["rput"][0] == L:
                h = h.clone()
                h[0, st["tail"]] = st["rput"][1].to(h.device, h.dtype)
                ch = True
            if st["radd"] is not None and st["radd"][0] == L:
                h = h.clone()
                h[0, st["tail"]] = (h[0, st["tail"]].float() + st["radd"][1].to(h.device)).to(h.dtype)
                ch = True
            if not ch:
                return None
            return ((h, *args[1:]), kw) if args else (args, {**kw, "hidden_states": h})
        return f

    def attn_pre(m, args, kw):
        if not st["ko_full"] or not st["verdict"]:
            return None
        h = kw["hidden_states"] if "hidden_states" in kw else args[0]
        T = h.shape[1]
        neg = torch.finfo(h.dtype).min
        mk = torch.triu(torch.full((T, T), neg, dtype=h.dtype, device=h.device), 1)
        ti = torch.tensor(st["tail"], device=h.device)
        vi = torch.tensor(st["verdict"], device=h.device)
        mk[ti[:, None], vi[None, :]] = neg
        return args, {**kw, "attention_mask": mk[None, None]}

    hooked, WN = [], {}
    for name, m in R.hf.named_modules():
        if "visual" in name or "mtp" in name:
            continue
        g = re.fullmatch(r".*\.layers\.(\d+)\.linear_attn", name)
        if g:
            L = int(g[1])
            m.register_forward_pre_hook(lin_pre(L), with_kwargs=True)
            m.register_forward_hook(lin_post)
            if L in LIN:
                m.norm.register_forward_pre_hook(norm_pre(L, m.num_v_heads))
                m.norm.register_forward_hook(norm_post(L, m.num_v_heads))
                WN[L] = m.norm.weight.detach().float().cpu()
                hooked.append(("n", L))
        g = re.fullmatch(r".*\.layers\.(\d+)\.self_attn", name)
        if g and int(g[1]) in FULL_EARLY:
            m.register_forward_pre_hook(attn_pre, with_kwargs=True)
            hooked.append(("a", int(g[1])))
        g = re.fullmatch(r".*\.layers\.(\d+)", name)
        if g and int(g[1]) in RES:
            m.register_forward_pre_hook(dec_pre(int(g[1])), with_kwargs=True)
            hooked.append(("r", int(g[1])))
    assert sorted(hooked) == sorted([("n", L) for L in LIN] + [("a", L) for L in FULL_EARLY] + [("r", L) for L in RES]), hooked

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
        verdict = [j for j, x in enumerate(lab) if x == "verdict"]
        cnt, slots = {}, []
        for j in tail:
            sg = lab[j]
            k = cnt.get(sg, 0)
            cnt[sg] = k + 1
            slots.append((q, sg, k) if sg == "qname" else (sg, k))
        return {"tail": tail, "slots": slots, "verdict": verdict}

    def forward(text, S, want=(), **kw):
        st.update(save={} if want else None, want=set(want), tail=S["tail"], verdict=S["verdict"], L=None,
                  vadd=kw.get("vadd"), gput=kw.get("gput"), rput=kw.get("rput"), radd=kw.get("radd"),
                  ko_full=kw.get("ko_full", False), ko_lin=kw.get("ko_lin", False))
        m = R.margins([text])[0]["m"]
        s = st["save"]
        st.update(save=None, vadd=None, gput=None, rput=None, radd=None, ko_full=False, ko_lin=False)
        return m, s

    # ---------------- pass 1: unedited runs
    t0 = time.time()
    P = []
    for q, i in obs:
        h = history(items[i]["tests"]["ct_appendix"]["B"])
        T = {x: prompt(h, line_text(q, x), q) for x in ("pending", *LINE.values())}
        c = {"q": q, "i": i, "T": T, "base": {"pending": R.margins([T["pending"]])[0]["m"]}, "S": {}, "D": {}}
        for v, x in LINE.items():
            c["S"][v] = segs(T[x], q, h)
            c["base"][v], c["D"][v] = forward(T[x], c["S"][v], want=("v", "x", "r"))
        assert c["S"]["yes"]["slots"] == c["S"]["no"]["slots"], f"layout differs between the lines ({q}, {i})"
        P.append(c)
        if len(P) in (1, 5) or len(P) % 50 == 0:
            print(f"pass 1: {len(P)}/{len(obs)}  {time.time() - t0:.0f}s", flush=True)
    n = len(P)
    g = np.array([c["q"] for c in P])
    s0 = np.array([c["base"]["pending"] for c in P])
    IDX = {q: np.where(g == q)[0] for q in ASK}
    fold = np.zeros(n, int)
    for q, idx in IDX.items():
        fold[idx[np.argsort(s0[idx])]] = np.arange(len(idx)) % 2
    stats = {"n": n}

    # ---------------- fmt: start directions in v and s_hat (as format_test round 2)
    V = {v: [{L: c["D"][v]["v", L].double().numpy() for L in LIN} for c in P] for v in LINE}

    def parts(v, tr):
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
        num, den = {}, {}
        for k in it:
            for L in LIN:
                for t, sl in enumerate(P[k]["S"]["yes"]["slots"]):
                    num[L, sl] = num.get((L, sl), 0) + y[k] * Z[k][L][t]
                    den[L, sl] = den.get((L, sl), 0) + y[k] ** 2
        return {key: num[key] / den[key] for key in num}
    B = {"yes": [None] * n, "no": [None] * n}
    shat = np.zeros(n)
    for f_ in (0, 1):
        tr, te = fold != f_, fold == f_
        for v in LINE:
            Z, y = parts(v, tr)
            d = direction(Z, y, np.where(tr)[0])
            for k in np.where(te)[0]:
                B[v][k] = {L: np.stack([d[L, sl] for sl in P[k]["S"]["yes"]["slots"]]) for L in LIN}
            if v == "no":
                Fm = np.stack([np.concatenate([Z[k][L].mean(0) for L in LIN]) for k in range(n)])
                shat[te] = ridge_cv(Fm[tr], y[tr], Fm[te])
    del V

    # ---------------- gates, normed readout, channel analysis (step 1)
    Gt = {v: [torch.stack([F.silu(c["D"][v]["z", L]) for L in LIN]) for c in P] for v in LINE}   # 4 x T x nh x dv

    def xhat(c, v):
        x = torch.stack([c["D"][v]["x", L] for L in LIN]).float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        return x * torch.stack([WN[L] for L in LIN])[:, None, None, :]
    GS = {v: {q: sum(Gt[v][k] for k in idx) for q, idx in IDX.items()} for v in LINE}

    def gm_loo(j):
        q = P[j]["q"]
        return (GS["yes"][q] - Gt["yes"][j]) / (len(IDX[q]) - 1)
    dg = torch.stack([(Gt["yes"][k] - Gt["no"][k]).mean(1) for k in range(n)]).mean(0)          # 4 x nh x dv
    shp = dg.shape

    def slope(v, sel, idx_):
        X = torch.stack([xhat(P[k], v) for k in sel])                                        # m x 4 x T x nh x dv
        y = torch.tensor(s0[sel] - s0[sel].mean(), dtype=torch.float32)
        return torch.einsum("m,mlthd->lthd", y, X - X.mean(0)) / (y @ y)
    s2 = {}
    for v in LINE:
        acc = torch.zeros(shp)
        for q, idx in IDX.items():
            b0, b1 = slope(v, idx[fold[idx] == 0], idx), slope(v, idx[fold[idx] == 1], idx)
            acc += (b0 * b1).sum(1)
        s2[v] = acc
    MASK = {}
    for f_ in (0, 1):
        acc = torch.zeros(shp)
        for q, idx in IDX.items():
            acc += slope("yes", idx[fold[idx] != f_], idx).pow(2).sum(1)
        thr = torch.quantile(acc.flatten(1), 1 - TOP, dim=1)
        MASK[f_] = acc >= thr[:, None, None]
    rng = np.random.default_rng(0)
    dgn = dg.numpy()
    for v in LINE:
        sv = s2[v].numpy()
        r = float(np.corrcoef(dgn.ravel(), sv.ravel())[0, 1])
        rk = lambda x: np.argsort(np.argsort(x))
        rs = float(np.corrcoef(rk(dgn.ravel()), rk(sv.ravel()))[0, 1])
        null = []
        for _ in range(1000):
            perm = np.stack([rng.permutation(sv[l].ravel()) for l in range(len(LIN))])
            null.append(np.corrcoef(dgn.ravel(), perm.ravel())[0, 1])
        top = sv >= np.quantile(sv.reshape(len(LIN), -1), 1 - TOP, axis=1)[:, None, None]
        stats[f"step1_{v}"] = {"corr": r, "spearman": rs, "null975": float(np.percentile(null, 97.5)),
                               "p_perm": float(np.mean(np.abs(null) >= abs(r))),
                               "dg_top": float(dgn[top].mean()), "dg_rest": float(dgn[~top].mean()),
                               "per_layer_corr": [float(np.corrcoef(dgn[l].ravel(), sv[l].ravel())[0, 1]) for l in range(len(LIN))]}
    stats["mean_gate"] = {v: float(torch.stack([Gt[v][k].mean() for k in range(n)]).mean()) for v in LINE}
    print("step 1:", json.dumps({k: v for k, v in stats.items() if k.startswith("step1")}), flush=True)

    # ---------------- residual mean differences (step 3)
    RS = {L: {q: sum(P[k]["D"]["yes"]["r", L].float() - P[k]["D"]["no"]["r", L].float() for k in idx) for q, idx in IDX.items()}
          for L in DRES}

    def dres(j, L):
        q = P[j]["q"]
        return (RS[L][q] - (P[j]["D"]["yes"]["r", L].float() - P[j]["D"]["no"]["r", L].float())) / (len(IDX[q]) - 1)

    # ---------------- pass 2
    VS = {}
    fh = (out / "rows.jsonl").open("w")
    gen = torch.Generator().manual_seed(0)
    for j, c in enumerate(P):
        row = {"q": c["q"], "i": c["i"], "base": c["base"], "patch": {}, "p": {}, "pL": {}}
        bl, bu = B["yes"][j], B["no"][j]
        fmt = {L: torch.tensor((bl[L] - bu[L]) * shat[j], dtype=torch.float32) for L in LIN}
        gu, gl, gm = Gt["no"][j], Gt["yes"][j], gm_loo(j)
        ax = gl - gu
        mk = MASK[fold[j]][:, None]
        for v in LINE:
            for cn in CONDS[v]:
                kw = {}
                if cn == "none":
                    row["patch"][f"{v}|none"] = c["base"][v]
                    continue
                pp = cn.split("+")
                if "fmt" in pp:
                    kw["vadd"] = fmt
                gn = None
                if cn == "self":
                    gn = gu
                elif "Gm" in pp:
                    gn = gm
                elif "Gstart" in pp:
                    gn = torch.where(mk, gm, gu)
                elif "Grest" in pp:
                    gn = torch.where(mk, gu, gm)
                elif "Guni" in pp:
                    gn = gu * gm.mean((-1, -2), keepdim=True) / gu.mean((-1, -2), keepdim=True)
                if gn is not None:
                    kw["gput"] = {L: gn[l] for l, L in enumerate(LIN)}
                if cn.startswith("res"):
                    L = int(cn[3:])
                    kw["rput"] = (L, c["D"]["yes"]["r", L])
                if cn.startswith("ko"):
                    kw["ko_full"] = cn in ("ko_full", "ko_both")
                    kw["ko_lin"] = cn in ("ko_lin", "ko_both")
                if cn[0] == "d" and cn[1:].isdigit():
                    L = int(cn[1:])
                    kw["radd"] = (L, dres(j, L) * (1 if v == "no" else -1))
                if cn.startswith("rand"):
                    L = int(cn[4:])
                    d_ = dres(j, L)
                    r_ = torch.randn(d_.shape, generator=gen)
                    kw["radd"] = (L, r_ * d_.norm(dim=-1, keepdim=True) / r_.norm(dim=-1, keepdim=True))
                save_v = cn.startswith(VSAVE)
                m, s = forward(c["T"][LINE[v]], c["S"][v], want=("z", "v") if save_v else ("z",), **kw)
                row["patch"][f"{v}|{cn}"] = m
                if gn is None:
                    ga = torch.stack([F.silu(s["z", L]) for L in LIN])
                    row["p"][f"{v}|{cn}"] = float(((ga - gu) * ax).sum() / (ax * ax).sum())
                    row["pL"][f"{v}|{cn}"] = [float(((ga[l] - gu[l]) * ax[l]).sum() / (ax[l] * ax[l]).sum()) for l in range(len(LIN))]
                if save_v:
                    VS.setdefault(f"{v}|{cn}", [None] * n)[j] = torch.stack([s["v", L] for L in LIN])
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        if j in (0, 2) or (j + 1) % 25 == 0:
            el = time.time() - t0
            print(f"pass 2: {j + 1}/{n}  {el:.0f}s", flush=True)

    # ---------------- format (onA) of the start in v under each saved condition
    for v in LINE:
        VS[f"{v}|none"] = [torch.stack([c["D"][v]["v", L] for L in LIN]) for c in P]

    def startvec(X):
        parts_ = {0: [], 1: []}
        for q, idx in IDX.items():
            for hh in (0, 1):
                sel = idx[fold[idx] == hh]
                Z = torch.stack([X[k] for k in sel]).float()
                Z = Z - Z.mean(0)
                y = torch.tensor(s0[sel] - s0[sel].mean(), dtype=torch.float32)
                parts_[hh].append((torch.einsum("n,nltd->ltd", y, Z) / (y @ y)).flatten())
        return [torch.cat(parts_[hh]).double() for hh in (0, 1)]
    ref = startvec(VS["yes|none"])
    rr = float(ref[0] @ ref[1])
    stats["onA"], stats["amt"] = {}, {}
    for key, X in VS.items():
        b = startvec(X)
        stats["onA"][key] = float(np.mean([float(b[a_] @ ref[1 - a_]) for a_ in (0, 1)]) / rr)
        stats["amt"][key] = float(np.sqrt(max(float(b[0] @ b[1]), 0) / rr))
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(f"done  {time.time() - t0:.0f}s", flush=True)


def analyse(out):
    rows = [json.loads(v) for v in (out / "rows.jsonl").read_text().splitlines()]
    S = json.loads((out / "stats.json").read_text()) if (out / "stats.json").exists() else {}
    g, pid = np.array([r["q"] for r in rows]), np.array([r["i"] for r in rows])
    own = np.array([r["base"]["pending"] for r in rows])
    rng, Pp = np.random.default_rng(0), np.unique(pid)
    W = [np.ones(len(rows))] + [np.bincount(rng.choice(Pp, len(Pp)), minlength=pid.max() + 1)[pid].astype(float)
                                for _ in range(NBOOT)]

    def fit(y, w):
        A, z = own[:, None].astype(float).copy(), np.array(y, float)
        for q in np.unique(g):
            m = g == q
            if not w[m].sum():
                continue
            A[m] -= np.average(A[m], axis=0, weights=w[m])
            z[m] -= np.average(z[m], weights=w[m])
        return float((A[:, 0] * z * w).sum() / (A[:, 0] ** 2 * w).sum())

    def cell(y):
        B = np.array([fit(y, w) for w in W])
        return f"{B[0]:+.2f} [{np.percentile(B[1:], 2.5):+.2f},{np.percentile(B[1:], 97.5):+.2f}]"
    L = [f"{len(rows)} patient-questions. k = slope of the answer on S0 within disease [95% CI, patients resampled]; "
         "p = tail gate between own unlikely (0) and own likely (1); onA = start along A in v (likely = 1)."]
    chk = max(abs(r["patch"]["no|self"] - r["base"]["no"]) for r in rows)
    chk0 = max(abs(r["patch"]["no|res0"] - r["base"]["no"]) for r in rows)
    L.append(f"Checks: own gate put back, largest change {chk:.3f}; res0, largest change {chk0:.3f} logit")
    for key in ("step1_yes", "step1_no"):
        if key in S:
            s = S[key]
            L.append(f"Step 1 ({'likely' if key.endswith('yes') else 'unlikely'} readout): corr(gate drop, start strength) "
                     f"{s['corr']:+.3f} (Spearman {s['spearman']:+.3f}; permutation 97.5% {s['null975']:+.3f}, p {s['p_perm']:.3f}); "
                     f"per layer {['%+.2f' % x for x in s['per_layer_corr']]}; gate drop on start channels {s['dg_top']:+.4f} "
                     f"vs rest {s['dg_rest']:+.4f}")
    if "mean_gate" in S:
        L.append(f"mean gate on the tail: likely {S['mean_gate']['yes']:.4f}  unlikely {S['mean_gate']['no']:.4f}")
    onA, amt = S.get("onA", {}), S.get("amt", {})
    for v, lab in (("yes", "likely"), ("no", "unlikely")):
        L.append("")
        for cn in CONDS[v]:
            if cn == "self":
                continue
            key = f"{v}|{cn}"
            y = np.array([r["patch"][key] for r in rows])
            s = f"  {lab:9s} {cn:11s} k {cell(y)}  ({(y - own).mean():+.1f})"
            if key in rows[0]["p"]:
                p = np.mean([r["p"][key] for r in rows])
                pl = np.mean([r["pL"][key] for r in rows], 0)
                s += f"   p {p:+.2f} (layers {' '.join('%+.2f' % x for x in pl)})"
            if key in onA:
                s += f"   onA {onA[key]:+.2f} amt {amt[key]:.2f}"
            L.append(s)
    print("\n".join(L))
    (out / "REPORT.txt").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--margins", default="results/attractor/scope_qwen35/margins.json")
    ap.add_argument("--out", default="results/attractor/gate_qwen35")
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
