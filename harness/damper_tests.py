"""Checks 3-5 on the late damping (PLAN_attractor §3.1.2). Non-medical general pool, natural prompts, answer position.

Every run edits the residual stream at the answer position at the OUTPUT of decoder layer --cut (Qwen 27: the
downstream a28..m31 are all counterweights; Llama 29: downstream a30..m31, m30 the main one), or (check 4) one
attention block's output, and records margins + every block's direct contribution (same Monitor as the follow-up).
Raw results go to <out>/<check>_<cond>.json; results/attractor/scripts/damper_report.py summarises them.

--check 3  does the late give-back READ the start kept off the answer direction?
           Directions: PLS on the residual at --cut (harness/resid_dump.py output), target S0, after projecting out the
           answer readout u = wg/|wg|; fitted on the follow-up's 'fit' half of the patients, so the other half is
           held out. Edit: mean-ablate the subspace (x <- x - V^T (V x - mean over the cell's patients)), i.e. the
           patient differences along V are removed, the average is kept.
           conds: pls1, pls3, pls8 (rank), rand8 (8 random directions orthogonal to u), ans (u itself).
           Prediction if the late layers read the start there: the downstream S0-slope (give-back) falls for plsN,
           not for rand8.
--check 4  (Qwen, full-attention block a31 only) WHERE does a31 read the start from?
           a31's output at the answer position is split exactly by source position group (pre / bg = background /
           new = the new-information sentence / q = the question / tail / self = answer token):
           part_G = o_proj( sigmoid(gate) * sum_{j in G} alpha_hj v_j ). The natural pass stores every part; a run
           'mean_G' replaces part_G by its cell mean (patient differences from that source removed, average kept).
--check 5  what TRIGGERS the damping? Add a vector at the answer position at --cut:
           ans+  / ans-   u * c_k, c_k = +/- 0.5 (S0_k - mean S0) logit-equivalents (patient-dependent, answer direction)
           feat  / rand   same norm per patient along the top PLS direction (start 'in another format') / a random
                          direction orthogonal to u
           mean+ / mean-  u * (+/-1 logit-equivalent), the same for every patient (tests damping of the average push;
                          compare sides N and P: the Qwen negative push is cancelled 100% by the late blocks,
                          the positive one 35%)
           logit-equivalent = scaled by the natural final RMS / |wg|, so the direct effect on the margin is ~ the
           stated number. Gain = change of the downstream blocks / direct change (computed in the report).

  python -u -m harness.damper_tests --check 3 --model Qwen/Qwen3.5-9B --cut 27 \
      --fu /projects/p53430/medllm/attractor_gen/qwen35/fu --resid /projects/p53430/medllm/attractor_gen/qwen35/resid \
      --selection /projects/p53430/medllm/attractor_gen/qwen35/probe/selection.json \
      --out /projects/p53430/medllm/attractor_gen/qwen35/damper
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from harness.attractor_followup import Monitor
from harness.attractor_units import Units
from harness.diagnose import DOMAINS, Runner, build_items, set_domain


# ---------------------------------------------------------------- directions (checks 3, 5)
def pls_dirs(X, y, u, r):
    """PLS1 weight directions for y from X with u projected out; orthonormal, orthogonal to u. X (n, d)."""
    Xc = X - X.mean(0)
    Xc = Xc - np.outer(Xc @ u, u)
    yc = y - y.mean()
    W = []
    for _ in range(r):
        w = Xc.T @ yc
        w /= np.linalg.norm(w) + 1e-12
        t = Xc @ w
        tt = t @ t + 1e-12
        Xc = Xc - np.outer(t, (t @ Xc) / tt)
        yc = yc - t * (t @ yc) / tt
        W.append(w)
    W = np.stack(W)
    W = W - np.outer(W @ u, u)
    Q, _ = np.linalg.qr(W.T)
    return Q.T                                           # (r, d)


def rand_dirs(d, r, u, rng):
    W = rng.standard_normal((r, d))
    W = W - np.outer(W @ u, u)
    Q, _ = np.linalg.qr(W.T)
    return Q.T


# ---------------------------------------------------------------- source groups (check 4)
SECTIONS = [("bg", "Background:\n", "\n\nNew information:"), ("new", "New information:\n", "\n\n"),
            ("q", None, "\n\nAnswer Yes or No only.")]


def token_groups(R, text):
    """Group id per token of the chat-formatted prompt: pre / bg / new / q / tail / self."""
    chat = R.chat(text)
    enc = R.tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    off = enc["offset_mapping"]
    base = chat.find(text)
    spans = {}
    b0 = text.find("Background:\n") + len("Background:\n")
    b1 = text.find("\n\nNew information:")
    n0 = b1 + len("\n\nNew information:\n")
    n1 = text.find("\n\n", n0)
    q0 = n1 + 2
    q1 = text.find("\n\nAnswer Yes or No only.")
    assert min(b0, b1, n0, n1, q1) > 0, "unexpected prompt layout"
    spans = {"bg": (b0, b1), "new": (n0, n1), "q": (q0, q1)}
    g = []
    for k, (a, b) in enumerate(off):
        c = (a + b) / 2 - base
        lab = "pre" if c < b0 else "tail"
        for name, (s0, s1) in spans.items():
            if s0 <= c < s1:
                lab = name
        g.append(lab)
    g[-1] = "self"
    return enc["input_ids"], g


GROUPS = ["pre", "bg", "new", "q", "tail", "self"]


class AttnSplit:
    """Wraps one full-attention module: exact split of its answer-position output by source group, optional patch."""

    def __init__(self, att, rope_fn):
        self.att, self.rope, self.orig = att, rope_fn, att.forward
        self.groups, self.parts, self.patch, self.err = None, None, None, 0.0
        att.forward = self.forward

    def forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, **kw):
        out, w = self.orig(hidden_states, position_embeddings, attention_mask, past_key_values, **kw)
        a = self.att
        with torch.no_grad():
            h = hidden_states.float()
            T, hd = h.shape[1], a.head_dim
            qg = a.q_proj.weight.float() @ h[0, -1]
            gated = qg.numel() == 2 * a.config.num_attention_heads * hd
            if gated:
                q, gate = torch.chunk(qg.view(-1, 2 * hd), 2, dim=-1)
                gate = torch.sigmoid(gate.reshape(-1))
            else:
                q, gate = qg.view(-1, hd), None
            k = (h[0] @ a.k_proj.weight.float().T).view(T, -1, hd)
            v = (h[0] @ a.v_proj.weight.float().T).view(T, -1, hd)
            if hasattr(a, "q_norm"):
                q, k = a.q_norm(q.to(hidden_states.dtype)).float(), a.k_norm(k.to(hidden_states.dtype)).float()
            cos, sin = position_embeddings
            # rotate with the model's own apply_rotary_pos_emb (handles partial rotary): q at the last position only
            q4 = q[None, :, None, :]                                                               # (1, H, 1, hd)
            k4 = k.permute(1, 0, 2)[None]                                                          # (1, KV, T, hd)
            q4, _ = self.rope(q4, q4, cos[:, -1:].float(), sin[:, -1:].float())
            _, k4 = self.rope(k4, k4, cos.float(), sin.float())
            grp = a.config.num_attention_heads // a.config.num_key_value_heads
            kk = k4[0].repeat_interleave(grp, 0)                                                   # (H, T, hd)
            vv = v.permute(1, 0, 2).repeat_interleave(grp, 0)                                      # (H, T, hd)
            alpha = torch.softmax((q4[0] @ kk.transpose(1, 2)).squeeze(1) * a.scaling, dim=-1)     # (H, T)
            Wo = a.o_proj.weight.float()
            parts = []
            for gname in GROUPS:
                m = torch.tensor([x == gname for x in self.groups], device=h.device, dtype=torch.float32)
                o = (alpha * m).unsqueeze(-1).mul(vv).sum(1).reshape(-1)                           # (H*hd,)
                if gate is not None:
                    o = o * gate
                parts.append(Wo @ o)
            parts = torch.stack(parts)                                                             # (G, d)
            full = out[0, -1].float()
            self.err = float((parts.sum(0) - full).norm() / (full.norm() + 1e-9))
            self.parts = parts.cpu()
            if self.patch is not None:
                gi, mean_part = self.patch
                out = out.clone()
                out[0, -1] = (full - parts[gi] + mean_part.to(h.device)).to(out.dtype)
        return out, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", type=int, required=True, choices=[3, 4, 5])
    ap.add_argument("--model", required=True)
    ap.add_argument("--fu", required=True)
    ap.add_argument("--resid", default="", help="harness/resid_dump.py output (checks 3, 5)")
    ap.add_argument("--selection", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cut", type=int, default=27, help="edit at the output of this decoder layer (checks 3, 5)")
    ap.add_argument("--attn", default="a31", help="check 4: the full-attention block to split")
    ap.add_argument("--conds", default="", help="subset of conditions (default: all of the check)")
    ap.add_argument("--domain", default="general", choices=list(DOMAINS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--wordings", type=int, default=0, help="keep only the first N wordings per test (0 = all)")
    ap.add_argument("--on-b", action="store_true", help="check 5 only: run on the NO-RESULT prompts (is the damping "
                                                        "there without a result?); conds ans+/ans-/mean+/mean-")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    set_domain(args.domain)
    fu, out = Path(args.fu), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((fu / "A.json").read_text())
    cells = [tuple(c) for c in meta["cells"]]
    if args.wordings:
        keep = {}
        for t, w, _ in cells:
            keep.setdefault(t, [])
            if w not in keep[t]:
                keep[t].append(w)
        cells = [c for c in cells if c[1] in keep[c[0]][:args.wordings]]
    cidx = {c: j for j, c in enumerate(tuple(x) for x in meta["cells"])}   # index in the follow-up / resid dump
    if args.on_b:
        assert args.check == 5, "--on-b is for check 5"
        cells = [(t, "B", "B") for t in dict.fromkeys(c[0] for c in cells)]
    fitmask = {t: np.array(v) for t, v in meta["fit"].items()}
    sel = json.loads(Path(args.selection).read_text())
    if args.limit:
        sel = {t: v[:args.limit] for t, v in sel.items()}
    items = build_items(DOMAINS[args.domain]["pool"], 0, "orig", args.domain)
    by_id = {it["hadm_id"]: it for it in items}
    A = np.load(fu / "A.npz")
    S0 = {t: A[f"mB|{t}"][:len(sel[t])].astype(np.float64) for t in sel}
    rng = np.random.default_rng(args.seed)

    R = Runner(args.model, args.device, 1)
    U = Units(R, [])
    M = Monitor(R, U)
    assert M.names == meta["names"]
    u_t = (U.wg / U.wg.norm()).float()
    u = u_t.cpu().numpy().astype(np.float64)
    wgn = float(U.wg.norm())
    ids_of = lambda s: R.tok(R.chat(s), add_special_tokens=False).input_ids
    prompt = lambda t, w, s, h: by_id[h]["tests"][t]["B"] if w == "B" else by_id[h]["tests"][t]["pairs"][w][s]
    ck = lambda cell: "|".join(cell)

    # residual edit at the output of decoder layer --cut, answer position
    edit = {"fn": None}
    layer = R.hf.get_submodule(f"{U.prefix}.{args.cut}")

    def lhook(mod, a, o):
        if edit["fn"] is None:
            return None
        hs = o[0] if isinstance(o, tuple) else o
        hs = hs.clone()
        hs[0, -1] = edit["fn"](hs[0, -1].float()).to(hs.dtype)
        return (hs,) + tuple(o[1:]) if isinstance(o, tuple) else hs
    layer.register_forward_hook(lhook)

    split = None
    if args.check == 4:
        L = int(args.attn[1:])
        att = R.hf.get_submodule(f"{U.prefix}.{L}").self_attn
        import importlib
        mod = importlib.import_module(type(att).__module__)
        split = AttnSplit(att, mod.apply_rotary_pos_emb)

    def run(t, w, s, h):
        txt = prompt(t, w, s, h)
        if split is not None:
            ids, g = token_groups(R, txt)
            assert ids == ids_of(txt), "offset tokenisation differs"
            split.groups = g
        else:
            ids = ids_of(txt)
        m = U.run(ids)[0]
        hf = U.cap["h_final"][0]
        rms = float(torch.sqrt((hf * hf).mean() + U.eps))
        return m, M.vec().tolist(), rms

    # ---------------- natural pass (also the reference for every condition)
    tag = "c5B" if args.on_b else f"c{args.check}"
    npth = out / ("c5B_nat.json" if args.on_b else "c4_nat.json" if args.check == 4 else "c35_nat.json")  # 3, 5 share
    if npth.exists():
        nat = json.loads(npth.read_text())
    else:
        t0, nat, errs, pmeans = time.time(), {"results": {}}, [], {}
        for i, cell in enumerate(cells):
            t, w, s = cell
            ms, mons, rmss, parts = [], [], [], []
            for h in sel[t]:
                m, mon, rms = run(t, w, s, h)
                ms.append(m); mons.append(mon); rmss.append(rms)
                if split is not None:
                    parts.append(split.parts.numpy()); errs.append(split.err)
            r = {"m": ms, "mon": mons, "rms": rmss}
            if parts:
                P = np.stack(parts)                                          # (n, G, d)
                pmeans[f"mean|{cidx[cell]}"] = P.mean(0).astype(np.float32)
                r["read"] = ((P @ u) / np.array(rmss)[:, None]).tolist()      # each source's direct readout
            nat["results"][ck(cell)] = r
        if errs:
            nat["split_rel_err_max"] = float(np.max(errs))
            nat["groups"] = GROUPS
            np.savez(out / "c4_part_means.npz", **pmeans)
            print(f"check 4: max relative error of the source split {np.max(errs):.2e}", flush=True)
        npth.write_text(json.dumps(nat))
        print(f"natural pass: {(time.time() - t0) / 60:.1f} min", flush=True)

    # ---------------- conditions
    def residual_at_cut(cell):
        Z = np.load(Path(args.resid) / f"S_{cidx[cell]}.npz")           # dump files are numbered like the follow-up
        return Z["res"][:len(sel[cell[0]]), args.cut].astype(np.float64)

    if args.check == 3:
        names = ["pls1", "pls3", "pls8", "rand8", "ans"]
    elif args.check == 4:
        names = [f"mean_{g}" for g in GROUPS]
    else:
        names = ["ans+", "ans-", "mean+", "mean-"] if args.on_b else ["ans+", "ans-", "feat", "rand", "mean+", "mean-"]
    if args.conds:
        names = [n for n in names if n in args.conds.split(",")]
    PM = np.load(out / "c4_part_means.npz") if args.check == 4 else None

    for name in names:
        pth = out / f"{tag}_{name}.json"
        if pth.exists():
            continue
        t0, res = time.time(), {}
        for i, cell in enumerate(cells):
            t, w, s = cell
            y = S0[t]
            nr = nat["results"][ck(cell)]
            if args.check in (3, 5) and not args.on_b:
                X = residual_at_cut(cell)
                fm = fitmask[t][:len(y)]
                Vp = pls_dirs(X[fm], y[fm], u, 8)
                rnd = rand_dirs(len(u), 8, u, np.random.default_rng(args.seed + cidx[cell]))
            if args.check == 3:
                V = {"pls1": Vp[:1], "pls3": Vp[:3], "pls8": Vp, "ans": u[None], "rand8": rnd}[name]
                mu = torch.tensor((X @ V.T).mean(0), dtype=torch.float32, device=R.device)
                Vt = torch.tensor(V, dtype=torch.float32, device=R.device)
            ms, mons = [], []
            for k, h in enumerate(sel[t]):
                fn, split_patch = None, None
                if args.check == 3:
                    fn = lambda x, Vt=Vt, mu=mu: x - Vt.T @ (Vt @ x - mu)
                elif args.check == 5:
                    scale = nr["rms"][k] / wgn                       # logit-equivalent -> residual units
                    dev = float(y[k] - y.mean())
                    if name in ("ans+", "ans-"):
                        vec = (0.5 if name == "ans+" else -0.5) * dev * scale * u
                    elif name in ("feat", "rand"):
                        vec = 0.5 * dev * scale * (Vp[0] if name == "feat" else rnd[0])
                    else:
                        vec = (1.0 if name == "mean+" else -1.0) * scale * u
                    vt = torch.tensor(vec, dtype=torch.float32, device=R.device)
                    fn = lambda x, vt=vt: x + vt
                else:
                    gi = GROUPS.index(name[5:])
                    split_patch = (gi, torch.tensor(PM[f"mean|{cidx[cell]}"][gi], dtype=torch.float32))
                edit["fn"] = fn
                if split is not None:
                    split.patch = split_patch
                m, mon, _ = run(t, w, s, h)
                ms.append(m); mons.append(mon)
            edit["fn"] = None
            if split is not None:
                split.patch = None
            res[ck(cell)] = {"m": ms, "mon": mons}
        tmp = pth.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"check": args.check, "cond": name, "cut": args.cut, "results": res}))
        tmp.replace(pth)
        print(f"check {args.check} {name}: {(time.time() - t0) / 60:.1f} min", flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
