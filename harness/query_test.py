"""Qwen3.5-9B: how does "unlikely" stop the tail from taking the start? Query, memory or gate. (PLAN_attractor §3.6.11)

§3.6.8: in layers 14-18 the tail (tokens from the full stop after likely / unlikely to the answer template) takes the
start from the disease name in the result line under "X is likely" (k 0.59) and not under "X is unlikely" (0.11).
§3.6.9: the linear-attention memory still holds the start under "unlikely" (ratio 0.96-1.02 after the verdict word).

Layers 14, 16, 17, 18 are gated delta-rule linear attention. At a tail token t, per head:
    readout_t = S_t q_t            S_t = memory after token t (written by k, v, decay g, write strength beta)
    output_t  = out_proj( RMSnorm(readout_t) * silu(z_t) )
So three things can stop the start: the query q_t (what is asked for), the memory S_t as read (what the verdict word
and the tail themselves write: k, v, g, beta), and the output gate z_t. Layer 15 is full attention (query + gate).

Each condition swaps, at the tail tokens only, one of these from the SAME patient's other line (the two lines differ
only in the verdict word; every token position is the same). Outputs of layers 14-18 before the tail are put back to
their unswapped values (as in read_test), so a swap at the verdict word acts only through the memory.
  Q    query, layers 14,16,17,18            Z    output gate z, same layers
  W    writes k,v,g,beta on the tail        Wv   writes on the verdict word only (what the verdict stores)
  QZ, QW, ZW, QZW, QZWv (QZW + Wv = every input of the linear attention on the tail and the verdict word)
  Q@L  query in one layer                   Q:dot / Q:ques / Q:tmpl   query on part of the tail
  Q15, G15   layer 15 (full attention) query / its output gate;  Q+Q15;  ALL = QZWv + Q15 + G15
  self = QZWv taken from the prompt's OWN saved values (must change nothing)

Written before the run (k = slope of the answer on S0 within disease; base: likely 0.59, unlikely 0.11)
  query    in "unlikely", Q raises k by >= 0.2 AND by >= half of what QZWv raises; in "likely", Q (from "unlikely")
           lowers k by >= half of what QZWv lowers -> the verdict changes what the tail asks for
  memory   W or Wv does that and Q does not -> what is stored where the tail reads differs after all
  gate     Z does that and Q does not -> the start is fetched but shut off at the gate
  joint    no single part reaches half, a combination does -> say which combination; no single cause
  check    self = 0.000 change; QZWv in "unlikely" should come close to read_test cross:tail (0.50) minus layer 15
  observational (no CI claims): start signal in the raw readout (|patient part tracking S0|) and the readout size
           (RMS) per layer under likely / unlikely / unlikely+Q. "dilution" = RMS under unlikely >= 1.25 x likely
           with the start signal about equal -> the RMS norm shrinks the start's share.

Round 2 (--round 2, §3.6.12): §3.6.11 found that only W (the tail's own writes) works in both directions, but those
writes came from the SAME patient, so they may simply carry that patient's start (a copy) rather than change the reading.
The tail writes (k, v, g, beta on dot..tmpl, layers 14,16,17,18) are now taken from
  W     the same patient's other line (repeats §3.6.11)
  Wm    the MEAN over the other patients of the same disease, other line (leave-one-out): the line's shared content
        ("likely"/"unlikely" context), no patient-specific start
  Wo    the mean over the other patients, OWN line: removes only the patient part from the tail writes
  Wk / Wmk  only k, g, beta (where it is written, how much is erased);  Wvv / Wmv  only v (what is written)
Written before the run (k: likely 0.59, unlikely 0.11)
  context (a)  in "unlikely", Wm raises k by >= 0.2 AND by >= half of what W raises -> the shared "likely" writes change
               how the memory is read; the start does not have to be written by the tail
  copy (b)     in "unlikely", Wm raises k by < 0.1 while W raises it by >= 0.2, AND in "likely", Wo lowers k by >= 0.2
               -> the tail writes the start itself (a copy) under "likely" and does not under "unlikely"
  both / neither  anything in between: report the numbers, no label
  split        say whether v or k/g/beta carries the effect (the larger of the two, if >= half of its full version)

  python -m harness.query_test --out <dir> [--per 25] [--limit 2] [--round 2]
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
FULL = 15
SEGS = ("hdr", "rpre", "rname", "ris", "verdict", "dot", "qpre", "qname", "qpost", "tmpl")
TAIL = SEGS[5:]
PART = {"dot": ("dot",), "ques": ("qpre", "qname", "qpost"), "tmpl": ("tmpl",)}
LINE = {"yes": "own_yes", "no": "own_no"}
NBOOT = 500


def spec(c):
    """condition -> list of (what, layers, segments)"""
    T = TAIL
    one = {"Q": [("q", LIN, T)], "Z": [("z", LIN, T)], "W": [("w", LIN, T)], "Wv": [("w", LIN, ("verdict",))],
           "Q15": [("q15", (FULL,), T)], "G15": [("g15", (FULL,), T)]}
    if c in one:
        return one[c]
    if c.startswith("Q@"):
        return [("q", (int(c[2:]),), T)]
    if c.startswith("Q:"):
        return [("q", LIN, PART[c[2:]])]
    if c == "ALL":
        return spec("QZWv") + spec("Q15") + spec("G15")
    if c == "self":
        return spec("QZWv")
    if c == "Q+Q15":
        return spec("Q") + spec("Q15")
    if c == "QZWv":
        return spec("QZW") + spec("Wv")
    out = []                                                    # QZ, QW, ZW, QZW, QZWv
    for x in re.findall(r"Wv|Q|Z|W", c):
        out += one[x]
    return out


CONDS = ["none", "self", "Q", "Z", "W", "Wv", "QZ", "QW", "ZW", "QZW", "QZWv",
         *[f"Q@{L}" for L in LIN], *[f"Q:{p}" for p in PART], "Q15", "G15", "Q+Q15", "ALL"]
REC = ("base", "Q")
SPEC2 = {"W": ("kvgb", "other"), "Wk": ("kgb", "other"), "Wvv": ("v", "other"),
         "Wm": ("kvgb", "mother"), "Wmk": ("kgb", "mother"), "Wmv": ("v", "mother"), "Wo": ("kvgb", "mown")}
CONDS2 = ["none", "self", *SPEC2]                                             # conditions whose raw readouts are recorded


def run(a, items, out):
    import torch
    import transformers.models.qwen3_5.modeling_qwen3_5 as M
    from harness.diagnose import Runner
    R = Runner(a.model, a.device, 1)
    nh, hd = R.cfg.num_attention_heads, R.cfg.head_dim
    obs = pick(json.loads(Path(a.margins).read_text()), a.per)
    if a.limit:
        obs = [o for q in ASK for o in [x for x in obs if x[0] == q][:a.limit]]
    # save: dict or None; patch: {(what, L): (abs positions, values)}; keep: (a0, t0, {L: outputs a0..t0}); rec: dict
    st = {"L": None, "save": None, "patch": {}, "keep": None, "rec": None, "a0": 0, "tail": []}
    orig = M.torch_chunk_gated_delta_rule

    def delta(query, key, value, *args, **kw):
        L, a0 = st["L"], st["a0"]
        if L is not None:
            t = {"q": query, "k": key, "v": value, "g": kw["g"], "b": kw["beta"]}
            if st["save"] is not None:
                for n, x in t.items():
                    st["save"][n, L] = x[0, a0:].clone()
            P = [(n, st["patch"][n, L]) for n in t if (n, L) in st["patch"]]
            if P:
                t = {n: x.clone() for n, x in t.items()}
                for n, (idx, val) in P:
                    t[n][0, idx] = val.to(t[n].dtype)
                query, key, value = t["q"], t["k"], t["v"]
                kw = {**kw, "g": t["g"], "beta": t["b"]}
        return orig(query, key, value, *args, **kw)
    M.torch_chunk_gated_delta_rule = delta

    def lin_pre(L):
        def f(m, args, kw):
            st["L"] = L
        return f

    def norm_pre(L):
        def f(m, args):
            x, z = args
            T = x.shape[0] // m_heads[L]
            xv, zv = x.view(T, m_heads[L], -1), z.view(T, m_heads[L], -1)
            if st["save"] is not None:
                st["save"]["z", L] = zv[st["a0"]:].clone()
            if st["rec"] is not None:
                r = xv[st["tail"]].float()                      # tail x heads x dv, raw readout S q
                st["rec"][L] = (r.mean(0).half().cpu(), r.pow(2).mean(-1).sqrt().mean(0).cpu())
            if ("z", L) in st["patch"]:
                idx, val = st["patch"]["z", L]
                zv = zv.clone()
                zv[idx] = val.to(zv.dtype)
                return x, zv.reshape(z.shape)
            return None
        return f

    def qp15(m, args, o):
        a0 = st["a0"]
        if st["save"] is not None:
            st["save"]["qp", FULL] = o[0, a0:].clone()
        P = [(n, st["patch"][n, FULL]) for n in ("q15", "g15") if (n, FULL) in st["patch"]]
        if not P:
            return None
        o = o.clone()
        v = o.view(o.shape[0], o.shape[1], nh, 2 * hd)
        for n, (idx, val) in P:
            sl = slice(0, hd) if n == "q15" else slice(hd, 2 * hd)
            v[0, idx, :, sl] = val.view(len(idx), nh, 2 * hd)[:, :, sl].to(o.dtype)
        return o

    def post(L):
        def f(m, args, o):
            st["L"] = None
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
    hooked, m_heads = set(), {}
    for name, m in R.hf.named_modules():
        if "visual" in name:
            continue
        g = re.fullmatch(r".*\.layers\.(\d+)\.(self_attn|linear_attn)", name)
        if g and int(g[1]) in (*LIN, FULL):
            L = int(g[1])
            if g[2] == "linear_attn":
                assert L in LIN, name
                m.register_forward_pre_hook(lin_pre(L), with_kwargs=True)
                m.norm.register_forward_pre_hook(norm_pre(L))
                m_heads[L] = m.num_v_heads
            else:
                assert L == FULL, name
                m.q_proj.register_forward_hook(qp15)
            m.register_forward_hook(post(L))
            hooked.add(L)
    assert hooked == {*LIN, FULL}, hooked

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
        assert all(x is not None for x in lab[a0:]) and all(x is None for x in lab[:a0])
        return {"a0": a0, "t0": lab.index("dot"), "n": len(lab),
                "pos": {sg: [j for j, x in enumerate(lab) if x == sg] for sg in SEGS}}

    def forward(text, Sg, save=False, patch=None, keep=None, rec=False):
        st.update(save={} if save else None, patch=patch or {}, keep=keep, a0=Sg["a0"], rec={} if rec else None,
                  tail=[p for sg in TAIL for p in Sg["pos"][sg]], L=None)
        m = R.margins([text])[0]["m"]
        s, r = st["save"], st["rec"]
        st.update(save=None, patch={}, keep=None, rec=None)
        return m, s, r

    def build(c, S, src):
        """patch dict for condition c, values from the saved tensors src (both prompts share the layout S)"""
        a0, P = S["a0"], {}
        for what, Ls, sg in spec(c):
            pos = [p for x in sg for p in S["pos"][x]]
            rel = [p - a0 for p in pos]
            for L in Ls:
                if what == "w":
                    for n in ("k", "v", "g", "b"):
                        P[n, L] = (pos, src[n, L][rel])
                elif what in ("q15", "g15"):
                    P[what, L] = (pos, src["qp", L][rel])
                elif what == "z":
                    P["z", L] = (pos, src["z", L][rel])
                else:
                    P["q", L] = (pos, src["q", L][rel])
        return P
    fh, t0, c = (out / "rows.jsonl").open("w"), time.time(), 0
    if a.round == 2:
        return run2(a, items, obs, out, R, segs, forward, fh, torch)
    recs = {}
    for q, i in obs:
        h = history(items[i]["tests"]["ct_appendix"]["B"])
        T = {x: prompt(h, line_text(q, x), q) for x in ("pending", *LINE.values())}
        row = {"q": q, "i": i, "base": {"pending": R.margins([T["pending"]])[0]["m"]}, "patch": {}}
        Sg, D = {}, {}
        for v, x in LINE.items():
            Sg[v] = segs(T[x], q, h)
            row["base"][v], D[v], recs[q, i, v, "base"] = forward(T[x], Sg[v], save=True, rec=True)
        assert Sg["yes"]["pos"] == Sg["no"]["pos"], f"layout differs between the lines ({q}, {i})"
        for v in LINE:
            w = "no" if v == "yes" else "yes"
            S = Sg[v]
            keep = (S["a0"], S["t0"], {L: D[v]["out", L][:S["t0"] - S["a0"]] for L in (*LIN, FULL)})
            for cn in CONDS:
                src = D[v] if cn == "self" else D[w]
                P = {} if cn == "none" else build(cn, S, src)
                m, _, r = forward(T[LINE[v]], S, patch=P, keep=keep, rec=cn in REC)
                row["patch"][f"{v}|{cn}"] = m
                if r is not None:
                    recs[q, i, v, cn] = r
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        c += 1
        if c in (1, 3) or c % 10 == 0:
            s = time.time() - t0
            print(f"{c}/{len(obs)}  {s:.0f}s  (total about {s / c * len(obs) / 60:.0f} min)", flush=True)
    torch.save({k: v for k, v in recs.items()}, out / "readout.pt")


def run2(a, items, obs, out, R, segs, forward, fh, torch):
    t0, c = time.time(), 0
    WN = ("k", "v", "g", "b")
    for q in ASK:
        pats = [i for k, i in obs if k == q]
        T, Sg, D, base = {}, {}, {}, {}
        for i in pats:
            h = history(items[i]["tests"]["ct_appendix"]["B"])
            T[i] = {x: prompt(h, line_text(q, x), q) for x in ("pending", *LINE.values())}
            base[i] = {"pending": R.margins([T[i]["pending"]])[0]["m"]}
            for v, x in LINE.items():
                Sg[i, v] = segs(T[i][x], q, h)
                base[i][v], D[i, v], _ = forward(T[i][x], Sg[i, v], save=True)
            assert Sg[i, "yes"]["pos"] == Sg[i, "no"]["pos"], f"layout differs between the lines ({q}, {i})"
        relpos = lambda S: {sg: [p - S["a0"] for p in S["pos"][sg]] for sg in SEGS}
        ref = relpos(Sg[pats[0], "yes"])
        for i in pats:
            assert relpos(Sg[i, "yes"]) == ref, f"layout after the history differs between patients ({q}, {i})"
        rel = [p for sg in TAIL for p in ref[sg]]
        SM = {(v, n, L): sum(D[i, v][n, L][rel].float() for i in pats) for v in LINE for n in WN for L in LIN}
        for i in pats:
            row = {"q": q, "i": i, "base": base[i], "patch": {}}
            for v in LINE:
                w = "no" if v == "yes" else "yes"
                S = Sg[i, v]
                tail = [S["a0"] + p for p in rel]
                keep = (S["a0"], S["t0"], {L: D[i, v]["out", L][:S["t0"] - S["a0"]] for L in (*LIN, FULL)})
                for cn in CONDS2:
                    P = {}
                    if cn == "self":
                        P = {(n, L): (tail, D[i, v][n, L][rel]) for n in WN for L in LIN}
                    elif cn != "none":
                        names, src = SPEC2[cn]
                        for n in ("k", "v", "g", "b"):
                            if n not in names:
                                continue
                            for L in LIN:
                                if src == "other":
                                    val = D[i, w][n, L][rel]
                                else:
                                    x = w if src == "mother" else v
                                    val = (SM[x, n, L] - D[i, x][n, L][rel].float()) / (len(pats) - 1)
                                P[n, L] = (tail, val)
                    row["patch"][f"{v}|{cn}"] = forward(T[i][LINE[v]], S, patch=P, keep=keep)[0]
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            c += 1
            if c in (1, 3) or c % 10 == 0:
                s = time.time() - t0
                print(f"{c}/{len(obs)}  {s:.0f}s  (total about {s / c * len(obs) / 60:.0f} min)", flush=True)
        del D, SM


def analyse(out):
    rows = [json.loads(v) for v in (out / "rows.jsonl").read_text().splitlines()]
    g, pid = np.array([r["q"] for r in rows]), np.array([r["i"] for r in rows])
    own = np.array([r["base"]["pending"] for r in rows])
    rng, P = np.random.default_rng(0), np.unique(pid)
    W = [np.ones(len(rows))] + [np.bincount(rng.choice(P, len(P)), minlength=pid.max() + 1)[pid].astype(float)
                                for _ in range(NBOOT)]

    def fit(y, w):
        A, z = own.astype(float).copy(), np.array(y, float)
        for q in np.unique(g):
            m = g == q
            if not w[m].sum():
                continue
            A[m] -= np.average(A[m], weights=w[m])
            z[m] -= np.average(z[m], weights=w[m])
        return (A * z * w).sum() / (A * A * w).sum()

    def boot(y):
        return np.array([fit(y, w) for w in W])

    def fmt(B):
        return f"{B[0]:+.2f} [{np.percentile(B[1:], 2.5):+.2f},{np.percentile(B[1:], 97.5):+.2f}]"
    L = [f"{len(rows)} patient-questions. k = slope of the answer on S0 within disease [95% CI, patients resampled]; "
         "(move) = mean answer - mean S0.",
         "Swaps at the tail tokens only, from the same patient's other line; outputs of layers 14-18 before the tail put back."]
    chk = max(abs(r["patch"][f"{v}|{c}"] - r["base"][v]) for r in rows for v in LINE for c in ("none", "self"))
    L.append(f"Check, nothing swapped / own values swapped back: largest change {chk:.3f} logit")
    for x in ("pending", *LINE):
        y = np.array([r["base"][x] for r in rows])
        L.append(f"  no swap {x:8s} k {fmt(boot(y))}  ({(y - own).mean():+.1f})")
    conds = CONDS if "yes|QZWv" in rows[0]["patch"] else CONDS2
    tref = "QZWv" if conds is CONDS else "W"
    Bk = {v: {c: boot([r["patch"][f"{v}|{c}"] for r in rows]) for c in conds} for v in LINE}
    L.append(f"\n{'condition':10s}{'in the likely prompt':>30s}{'in the unlikely prompt':>30s}"
             f"{f'share of {tref}  likely / unlikely':>38s}")
    for c in conds[2:]:
        cells, sh = [], []
        for v in LINE:
            y = np.array([r["patch"][f"{v}|{c}"] for r in rows])
            cells.append(f"{fmt(Bk[v][c])} ({(y - own).mean():+.1f})")
            d = Bk[v][c] - Bk[v]["none"]
            tot = Bk[v][tref] - Bk[v]["none"]
            sh.append(f"{d[0] / tot[0]:+.2f}" if abs(tot[0]) > 0.05 else "n/a")
        L.append(f"{c:10s}{cells[0]:>30s}{cells[1]:>30s}{' / '.join(sh):>38s}")
    p = out / "readout.pt"
    if p.exists():
        L += readout(p, rows, own, g)
    print("\n".join(L))
    (out / "REPORT.txt").write_text("\n".join(L) + "\n")


def readout(p, rows, own, g):
    """observational: start signal and size of the raw readout S q on the tail (mean over tail tokens)"""
    import torch
    R = torch.load(p, weights_only=False)
    L = ["\nRaw readout S q on the tail, layers 14-18 (observational, mean over tail tokens).",
         "signal = |patient part tracking S0| x SD(S0), all heads;  rms = mean per-head size;  top heads by signal (likely - unlikely)"]
    keys = [(r["q"], r["i"]) for r in rows]
    s0 = own - np.array([own[g == q].mean() for q in g])
    sd = np.sqrt(np.mean(s0 ** 2))
    for Lr in LIN:
        L.append(f"  layer {Lr}")
        sig_h = {}
        for v, cn in (("yes", "base"), ("no", "base"), ("no", "Q"), ("yes", "Q")):
            if not all((q, i, v, cn) in R for q, i in keys):
                continue
            X = np.stack([R[q, i, v, cn][Lr][0].float().numpy() for q, i in keys])          # n x heads x dv
            rms = np.mean([R[q, i, v, cn][Lr][1].numpy() for q, i in keys])
            X = X - np.stack([X[g == q].mean(0) for q in g])
            b = np.einsum("n,nhd->hd", s0, X) / (s0 @ s0)
            sig_h[v, cn] = np.linalg.norm(b, axis=1) * sd
            lab = {"base": "", "Q": " + query of the other line"}[cn]
            L.append(f"    {('likely' if v == 'yes' else 'unlikely') + lab:36s} signal {np.linalg.norm(b) * sd:9.2e}   rms {rms:9.2e}   signal/rms {np.linalg.norm(b) * sd / rms:6.3f}")
        if ("yes", "base") in sig_h and ("no", "base") in sig_h:
            d = sig_h["yes", "base"] - sig_h["no", "base"]
            top = np.argsort(-d)[:5]
            L.append("    top heads: " + ", ".join(f"{Lr}.{h} ({sig_h['yes', 'base'][h]:.1e}/{sig_h['no', 'base'][h]:.1e})" for h in top))
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--margins", default="results/attractor/scope_qwen35/margins.json")
    ap.add_argument("--out", default="results/attractor/query_qwen35")
    ap.add_argument("--pool", default="data/sigmoid_pool.jsonl")
    ap.add_argument("--per", type=int, default=25, help="patients per asked disease")
    ap.add_argument("--limit", type=int, default=0, help="patients per disease (smoke test)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.analyse_only:
        from harness.diagnose import build_items
        run(a, build_items(a.pool, 0), out)
    analyse(out)


if __name__ == "__main__":
    main()
