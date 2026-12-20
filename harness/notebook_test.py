"""Qwen3.5-9B: under "unlikely", is the start missing from the tail's residual, or there but not in a form that is written?
(PLAN_attractor §3.6.13)

§3.6.12: under "likely" the tail tokens (full stop .. answer template) write the patient's start into the linear-attention
memory (v) of layers 14-18 and later tokens read it; under "unlikely" they do not write it. v is computed from the tail
token's own residual stream, so either
  H1 absent     the residual entering these layers holds (almost) no start under "unlikely"
  H2 unwritten  the residual holds the start, but in a direction the write (v) does not take
Everything is done on the tail tokens, residual stream at the input of decoder layer 14 (measures also at 16, 17, 18).

Step 1, measure (no intervention). Patient part = residual minus the disease mean; start signal = size of the part that
  tracks S0 (regression on S0), in the residual and in v, per line. Out-of-fold R2 of a ridge read-out of S0 from the
  residual (mean over tail tokens), 2 folds by patient.
Step 2, swap (same patient). Residual patient part at the layer-14 input on the tail replaced by the other line's:
  swapP  in "unlikely" (from "likely") and in "likely" (from "unlikely").
Step 3, move without adding information. d_l = direction of the start in the "likely" residual (per tail token, fitted on
  the other fold). s_hat = the start read out of the patient's OWN "unlikely" residual (ridge, other fold).
  inj_oracle  unlikely + d_l * true S0 (centred)        upper bound: the start, written where "likely" keeps it
  inj_hat     unlikely + d_l * s_hat                    only what the unlikely residual itself holds, moved there
  inj_other   unlikely + d_l * s_hat of ANOTHER patient  the answer must follow that patient's start
  inj_rand    unlikely + random direction, same size     must do nothing
  rm_oracle   likely   - d_l * true S0 (centred)        is d_l where "likely" carries the start? k should fall
  self        own residual put back                     must change nothing

Written before the run (k: likely 0.59, unlikely 0.11)
  step 1   H1 if the residual start signal under "unlikely" is <= 0.5 x "likely" at the layer-14 input;
           H2 if >= 0.8 x while the v start signal is <= 0.5 x
  step 2   swapP in "unlikely" raises k by >= 0.2 (the tail residual is the bottleneck); swapP in "likely" lowers k by
           >= 0.2 (the unlikely residual's patient part is not usable as it is)
  step 3   valid only if inj_oracle raises k by >= 0.2 and rm_oracle lowers it by >= 0.2.
           H2: inj_hat raises k by >= half of inj_oracle, inj_other follows the other patient (>= 0.2), inj_rand < 0.1
           H1: inj_hat raises k by < 1/4 of inj_oracle;  in between: report, no label
  limits   d_l and s_hat are fitted (on the other fold); s_hat can only carry what a linear read-out finds.

  python -m harness.notebook_test --out <dir> [--per 25] [--limit 3]
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from harness.origin_test import line_text, pick
from harness.scope_test import ASK, history, prompt

LIN = (14, 16, 17, 18)
RES = (14, 16, 17, 18)                  # residual inputs measured
INJ = 14                                # residual input patched
SEGS = ("hdr", "rpre", "rname", "ris", "verdict", "dot", "qpre", "qname", "qpost", "tmpl")
TAIL = SEGS[5:]
LINE = {"yes": "own_yes", "no": "own_no"}
CONDS = {"no": ["none", "self", "swapP", "inj_oracle", "inj_hat", "inj_other", "inj_rand"],
         "yes": ["none", "swapP", "rm_oracle"]}
NBOOT = 500


def ridge_cv(Xtr, ytr, Xte):
    """linear-kernel ridge, lambda by leave-one-out on the training set; returns predictions for Xte"""
    K = Xtr @ Xtr.T
    n = len(ytr)
    best = None
    for lam in np.trace(K) / n * np.logspace(-3, 3, 25):
        A = np.linalg.inv(K + lam * np.eye(n))
        H = K @ A
        loo = (ytr - H @ ytr) / (1 - np.diag(H))
        e = np.mean(loo ** 2)
        if best is None or e < best[0]:
            best = (e, A)
    return Xte @ Xtr.T @ (best[1] @ ytr)


def run(a, items, out):
    import torch
    import transformers.models.qwen3_5.modeling_qwen3_5 as M
    from harness.diagnose import Runner
    R = Runner(a.model, a.device, 1)
    obs = pick(json.loads(Path(a.margins).read_text()), a.per)
    if a.limit:
        obs = [o for q in ASK for o in [x for x in obs if x[0] == q][:a.limit]]
    st = {"save": None, "tail": [], "L": None, "add": None, "put": None}
    orig = M.torch_chunk_gated_delta_rule

    def delta(query, key, value, *args, **kw):
        if st["L"] is not None and st["save"] is not None:
            st["save"]["v", st["L"]] = value[0, st["tail"]].float().flatten(1).cpu()
        return orig(query, key, value, *args, **kw)
    M.torch_chunk_gated_delta_rule = delta

    def dec_pre(L):
        def f(m, args, kw):
            if args:
                hs, rest = args[0], args[1:]
            else:
                hs, rest = kw["hidden_states"], None
            if st["save"] is not None:
                st["save"]["r", L] = hs[0, st["tail"]].float().cpu()
            if L == INJ and (st["add"] is not None or st["put"] is not None):
                hs = hs.clone()
                if st["put"] is not None:
                    hs[0, st["tail"]] = st["put"].to(hs.device, hs.dtype)
                else:
                    hs[0, st["tail"]] = (hs[0, st["tail"]].float() + st["add"].to(hs.device)).to(hs.dtype)
                if rest is None:
                    return args, {**kw, "hidden_states": hs}
                return (hs, *rest), kw
            return None
        return f

    def lin_pre(L):
        def f(m, args, kw):
            st["L"] = L
        return f

    def lin_post(m, args, o):
        st["L"] = None
    hooked = set()
    for name, m in R.hf.named_modules():
        if "visual" in name:
            continue
        g = re.fullmatch(r".*\.layers\.(\d+)", name)
        if g and int(g[1]) in RES:
            m.register_forward_pre_hook(dec_pre(int(g[1])), with_kwargs=True)
            hooked.add(("dec", int(g[1])))
        g = re.fullmatch(r".*\.layers\.(\d+)\.linear_attn", name)
        if g and int(g[1]) in LIN:
            m.register_forward_pre_hook(lin_pre(int(g[1])), with_kwargs=True)
            m.register_forward_hook(lin_post)
            hooked.add(("lin", int(g[1])))
    assert hooked == {("dec", L) for L in RES} | {("lin", L) for L in LIN}, hooked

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
        a0 = lab.index("hdr")
        tail = [j for j, x in enumerate(lab) if x in TAIL]
        return {"a0": a0, "tail": tail, "rel": [j - a0 for j in tail]}

    def forward(text, S, save=False, add=None, put=None):
        st.update(save={} if save else None, tail=S["tail"], add=add, put=put, L=None)
        m = R.margins([text])[0]["m"]
        s = st["save"]
        st.update(save=None, add=None, put=None)
        return m, s

    # ---- pass 1: base and saved residuals, all patients
    t0 = time.time()
    P = []
    for q, i in obs:
        h = history(items[i]["tests"]["ct_appendix"]["B"])
        T = {x: prompt(h, line_text(q, x), q) for x in ("pending", *LINE.values())}
        c = {"q": q, "i": i, "T": T, "base": {"pending": R.margins([T["pending"]])[0]["m"]}, "S": {}, "D": {}}
        for v, x in LINE.items():
            c["S"][v] = segs(T[x], q, h)
            c["base"][v], c["D"][v] = forward(T[x], c["S"][v], save=True)
        assert c["S"]["yes"]["rel"] == c["S"]["no"]["rel"], f"layout differs between the lines ({q}, {i})"
        P.append(c)
    for q in ASK:
        rr = [c["S"]["yes"]["rel"] for c in P if c["q"] == q]
        assert all(r == rr[0] for r in rr), f"tail layout differs between patients ({q})"
    print(f"pass 1: {len(P)} patients  {time.time() - t0:.0f}s", flush=True)
    n = len(P)
    g = np.array([c["q"] for c in P])
    s0 = np.array([c["base"]["pending"] for c in P])
    # folds: alternate within disease by S0
    fold = np.zeros(n, int)
    for q in ASK:
        idx = np.where(g == q)[0]
        fold[idx[np.argsort(s0[idx])]] = np.arange(len(idx)) % 2
    # per patient: tail x D (layer-14 input). Tail length differs between diseases (the disease name), so directions are
    # fitted within disease; the read-out of S0 uses the mean over tail tokens and pools the diseases.
    X = {v: [c["D"][v]["r", INJ].double().numpy() for c in P] for v in LINE}
    IDX = {q: np.where(g == q)[0] for q in ASK}

    def dmean(Zs, idx):
        return np.mean([Zs[k] for k in idx], 0)
    dl, shat, s0c = [None] * n, np.zeros(n), np.zeros(n)
    r2 = {}
    for v in LINE:
        pred, ycv = np.zeros(n), np.zeros(n)
        for f_ in (0, 1):
            tr, te = fold != f_, fold == f_
            F, yc = np.zeros((n, X[v][0].shape[1])), np.zeros(n)
            for q, idx in IDX.items():
                it = idx[tr[idx]]
                mz, my = dmean(X[v], it), s0[it].mean()
                for k in idx:
                    F[k] = (X[v][k] - mz).mean(0)
                    yc[k] = s0[k] - my
                if v == "yes":
                    b = sum(yc[k] * (X[v][k] - mz) for k in it) / sum(yc[k] ** 2 for k in it)
                    for k in idx[te[idx]]:
                        dl[k] = b
            pred[te] = ridge_cv(F[tr], yc[tr], F[te])
            ycv[te] = yc[te]
            if v == "no":
                shat[te], s0c[te] = pred[te], yc[te]
        r2[v] = 1 - np.mean((ycv - pred) ** 2) / np.mean(ycv ** 2)
    print(f"out-of-fold R2 of S0 from the tail residual (layer-14 input): likely {r2['yes']:.2f}  unlikely {r2['no']:.2f}", flush=True)
    rng = np.random.default_rng(0)
    other = np.arange(n)
    for q, idx in IDX.items():
        other[idx] = np.roll(idx, 1)
    rnd = {}
    for q, idx in IDX.items():
        r_ = rng.standard_normal(X["yes"][idx[0]].shape)
        rnd[q] = r_ / np.linalg.norm(r_, axis=1, keepdims=True)
    tot = {v: {q: sum(X[v][k] for k in idx) for q, idx in IDX.items()} for v in LINE}
    # ---- pass 2
    fh = (out / "rows.jsonl").open("w")
    for j, c in enumerate(P):
        q = c["q"]
        nq = len(IDX[q])
        row = {"q": q, "i": c["i"], "other": P[other[j]]["i"], "s0_other": float(s0[other[j]]), "shat": float(shat[j]),
               "s0c": float(s0c[j]), "base": c["base"], "patch": {}}
        mean = {v: (tot[v][q] - X[v][j]) / (nq - 1) for v in LINE}
        for v in LINE:
            w = "no" if v == "yes" else "yes"
            S = c["S"][v]
            for cn in CONDS[v]:
                add = put = None
                if cn == "self":
                    put = X[v][j]
                elif cn == "swapP":
                    put = mean[v] + X[w][j] - mean[w]
                elif cn == "inj_oracle":
                    add = dl[j] * s0c[j]
                elif cn == "inj_hat":
                    add = dl[j] * shat[j]
                elif cn == "inj_other":
                    add = dl[j] * shat[other[j]]
                elif cn == "inj_rand":
                    add = rnd[q] * np.linalg.norm(dl[j], axis=1, keepdims=True) * shat[j]
                elif cn == "rm_oracle":
                    add = -dl[j] * s0c[j]
                tt = lambda x: None if x is None else torch.tensor(x, dtype=torch.float32)
                row["patch"][f"{v}|{cn}"] = c["base"][v] if cn == "none" else forward(c["T"][LINE[v]], S, add=tt(add), put=tt(put))[0]
        if j == 0:
            row["patch"]["no|none_hooked"] = forward(c["T"][LINE["no"]], c["S"]["no"])[0]
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        if j in (0, 2) or (j + 1) % 20 == 0:
            s = time.time() - t0
            print(f"pass 2: {j + 1}/{n}  {s:.0f}s", flush=True)
    # ---- step 1 measures (residual and v start signal per layer), within disease, averaged over diseases
    L_ = []
    for L in RES:
        out_ = {}
        for v in LINE:
            for kind in ("r", "v"):
                if (kind, L) not in P[0]["D"][v]:
                    continue
                sig = size = floor = 0.
                pr = np.random.default_rng(1)
                for q, idx in IDX.items():
                    Z = np.stack([P[k]["D"][v][kind, L].numpy() for k in idx])
                    Zc, yc = Z - Z.mean(0), s0[idx] - s0[idx].mean()
                    S = lambda y: np.sqrt(np.mean(np.sum((np.einsum("n,ntd->td", y, Zc) / (y @ y)) ** 2, -1))) * np.sqrt(np.mean(y ** 2))
                    sig += S(yc) ** 2 / len(IDX)
                    floor += np.mean([S(pr.permutation(yc)) ** 2 for _ in range(20)]) / len(IDX)
                    size += np.mean(np.sum(Zc ** 2, -1)) / len(IDX)
                out_[v, kind] = (float(np.sqrt(max(sig - floor, 0))), float(np.sqrt(size)), float(np.sqrt(sig)), float(np.sqrt(floor)))
        # direction of the start (same size, different format?): cosine between the lines' start vectors, corrected by
        # the split-half cosine within each line (1 = same direction, as far as noise allows)
        for kind in ("r", "v"):
            if (kind, L) not in P[0]["D"]["yes"]:
                continue
            cr, hy, hn = [], [], []
            for q, idx in IDX.items():
                B = {}
                for v in LINE:
                    Z = np.stack([P[k]["D"][v][kind, L].numpy() for k in idx]).astype(float)
                    Zc, yc = Z - Z.mean(0), s0[idx] - s0[idx].mean()
                    half = [idx_ for idx_ in (np.arange(len(idx)) % 2 == 0, np.arange(len(idx)) % 2 == 1)]
                    B[v] = [np.einsum("n,ntd->td", yc[h], Zc[h]).ravel() for h in half]
                cs = lambda x, y: x @ y / np.linalg.norm(x) / np.linalg.norm(y)
                cr.append(np.mean([cs(B["yes"][a_], B["no"][b_]) for a_ in (0, 1) for b_ in (0, 1) if a_ != b_]))
                hy.append(cs(*B["yes"]))
                hn.append(cs(*B["no"]))
            cr, hy, hn = np.mean(cr), np.mean(hy), np.mean(hn)
            out_["cos", kind] = (float(cr), float(hy), float(hn), float(cr / np.sqrt(max(hy * hn, 1e-9))))
        L_.append({"layer": L, **{f"{v}|{k}": out_[v, k] for v, k in out_}})
    (out / "measure.json").write_text(json.dumps({"r2": {k: float(x) for k, x in r2.items()}, "layers": L_}))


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
         "(move) = mean answer - mean S0. Patches on the tail tokens, residual at the input of layer 14."]
    chk = [abs(r["patch"]["no|self"] - r["base"]["no"]) for r in rows]
    chk += [abs(r["patch"]["no|none_hooked"] - r["base"]["no"]) for r in rows if "no|none_hooked" in r["patch"]]
    L.append(f"Check, own residual put back / hooks only: largest change {max(chk):.3f} logit")
    sh = np.array([r["shat"] for r in rows])
    sc = np.array([r["s0c"] for r in rows])
    L.append(f"s_hat (start read out of the unlikely residual, other fold) vs true centred S0: corr {np.corrcoef(sh, sc)[0, 1]:+.2f}, "
             f"slope {np.polyfit(sc, sh, 1)[0]:+.2f}")
    p = out / "measure.json"
    if p.exists():
        M = json.loads(p.read_text())
        L.append(f"Out-of-fold R2 of S0 from the tail residual (layer-14 input, mean over tail): likely {M['r2']['yes']:.2f}  unlikely {M['r2']['no']:.2f}")
        L.append("\nStep 1. Start signal (part of the patient part that tracks S0) on the tail, above the shuffled-S0 floor; ratio = unlikely / likely")
        L.append("        (raw signal / floor in the measure.json; the floor is what a regression on shuffled S0 finds with this many patients)")
        L.append(f"  {'':10s}{'residual: likely  unlikely  ratio  (start / patient part)':>58s}{'v: likely  unlikely  ratio':>34s}")
        for x in M["layers"]:
            s = f"  layer {x['layer']:<4d}"
            ry, rn = x["yes|r"], x["no|r"]
            s += f"{ry[0]:12.3f}{rn[0]:10.3f}{rn[0] / ry[0]:7.2f}   ({ry[0] / ry[1]:.2f} / {rn[0] / rn[1]:.2f})"
            if "yes|v" in x:
                vy, vn = x["yes|v"], x["no|v"]
                s += f"{vy[0]:14.4f}{vn[0]:10.4f}{vn[0] / vy[0]:7.2f}"
            L.append(s)
        L.append("\n  Direction of the start, likely vs unlikely (cosine across lines, other half; split-half within likely / unlikely; corrected)")
        for x in M["layers"]:
            for kind in ("r", "v"):
                if f"cos|{kind}" in x:
                    c_ = x[f"cos|{kind}"]
                    L.append(f"  layer {x['layer']:<4d} {'residual' if kind == 'r' else 'v':9s} cross {c_[0]:+.2f}   within {c_[1]:+.2f} / {c_[2]:+.2f}   corrected {c_[3]:+.2f}")
    L.append("\nSteps 2-3")
    for v, lab in (("yes", "likely"), ("no", "unlikely")):
        y = np.array([r["base"][v] for r in rows])
        L.append(f"  {lab:9s} none        k {cell(y)}  ({(y - own).mean():+.1f})")
        for cn in CONDS[v][1:]:
            if cn == "self":
                continue
            y = np.array([r["patch"][f"{v}|{cn}"] for r in rows])
            s = f"  {lab:9s} {cn:11s} k {cell(y)}  ({(y - own).mean():+.1f})"
            if cn == "inj_other":
                s += f"   two-start fit: own {cell(y, True, 0)} / other {cell(y, True, 1)}"
            L.append(s)
    print("\n".join(L))
    (out / "REPORT.txt").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--margins", default="results/attractor/scope_qwen35/margins.json")
    ap.add_argument("--out", default="results/attractor/notebook_qwen35")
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
