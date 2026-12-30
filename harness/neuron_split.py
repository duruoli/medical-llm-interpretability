"""Split the late MLPs (default the last two, m30 / m31) into neurons (PLAN_attractor §3.1.4).

Two jobs are known to sit in these layers, with opposite signs:
  damping   : a push along a direction that is currently strong (this prompt's candidates) is written back with the
              opposite sign (§3.1.3)
  give-back : the start S0, kept off the answer direction, is rewritten onto it (§3.1.2, check 3)
Questions: which neurons do each job; few or many; the same neurons for every prompt or chosen by the prompt (and
how: by being switched on = gate, or through the linear 'up' path of neurons that are already on); are the damping
and the give-back neurons the same; is the weaker damping under a negative result a matter of fewer neurons.

MLP neuron n (SwiGLU): a_n = silu(g_n) * u_n, written to the residual as a_n * W_down[:, n].

--part damp   prompts of a harness/damper_scope.py run (--scope). At the scope's main cut push +/-1 Yes-No
              logit-equivalent along: yn, ans (top1 - top2), cand rank 1..5, 5 random tokens (control). Record, at the
              last position, every neuron's activation change. Neuron contribution to the damping along d:
                  c_n = delta a_n * (W_down[:, n] . d) / push size        (sums over a layer to that layer's gain)
              split into the part through the gate and through up:
                  delta a_n ~ silu'(g_n) u_n delta g_n  +  silu(g_n) delta u_n
              -> <out>/damp/p<idx>.npz. Then the causal test: freeze the top-K damping neurons (their activation kept
              at the unpushed value while pushing), K = 32 / 128 / 512, the whole layer, and K random neurons;
              the drop of the gain says how much of the damping they carry -> <out>/damp/freeze.json
--part give   attractor patients (--domain abd or general, --selection, first wording per test). Per neuron the
              contribution to the Yes-No readout, a_n (W_down^T wg)_n / rms(h_final), on the no-result prompt and on
              the P / N result prompts; per cell its slope over patients on S0 (= the no-result margin).
              Slope > 0 on the result prompt = the neuron writes the start onto the answer (give-back).
              -> <out>/give_<domain>.npz. Causal: patient-mean patch (activation replaced by its cell mean over
              patients, average kept) of the top-K give-back neurons / K random / the top-K damping neurons
              -> change of k (slope of the final margin on S0) -> <out>/give_<domain>_patch.json

  python -u -m harness.neuron_split --part damp --model Qwen/Qwen3.5-9B --scope $S/scope/qwen35 --out $S/neurons/qwen35
  python -u -m harness.neuron_split --part give --model Qwen/Qwen3.5-9B --domain abd \
      --selection /projects/p53430/medllm/attractor/qwen35/selection.json --out $S/neurons/qwen35
Report: results/attractor/scripts/neuron_report.py
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from harness.attractor_units import Units, vslope
from harness.diagnose import DOMAINS, Runner, build_items, set_domain


def unit(v):
    return v / (v.norm() + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["damp", "give"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="", help="MLP layers to split (default: the last two)")
    ap.add_argument("--scope", default="", help="damp: harness/damper_scope.py output dir (prompts, top tokens, cut)")
    ap.add_argument("--domain", default="abd", choices=list(DOMAINS))
    ap.add_argument("--selection", default="")
    ap.add_argument("--k", default="32,128,512")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="smoke: prompts (damp) / patients per test (give)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Ks = [int(k) for k in args.k.split(",")]

    R = Runner(args.model, args.device, 1)
    U = Units(R, [])
    hf, dev, tok = R.hf, R.device, R.tok
    nL = R.cfg.num_hidden_layers
    layers = [int(x) for x in args.layers.split(",")] if args.layers else [nL - 2, nL - 1]
    mlps = {L: hf.get_submodule(f"{U.prefix}.{L}").mlp for L in layers}
    Wd = {L: mlps[L].down_proj.weight for L in layers}                      # (d, N)
    N = Wd[layers[0]].shape[1]
    wg = U.wg.float()
    wgn = float(wg.norm())
    read_wg = {L: (Wd[L].float().T @ wg) for L in layers}                   # (N,)

    # ---------------- hooks: gate / up outputs and down_proj input (activation), last position, whole batch
    cap = {}
    patch = {}            # L -> ("ref", idx) freeze to batch element 0 / ("val", idx, values (B?, k))

    def gate_h(L):
        def h(mod, a, o):
            cap[f"g{L}"] = o[:, -1].float()
        return h

    def up_h(L):
        def h(mod, a, o):
            cap[f"u{L}"] = o[:, -1].float()
        return h

    def down_pre(L):
        def h(mod, a):
            x = a[0]
            if L in patch:
                x = x.clone()
                p = patch[L]
                if p[0] == "ref":
                    x[:, -1, p[1]] = x[:1, -1, p[1]]
                else:
                    x[:, -1, p[1]] = p[2].to(x.dtype)
            cap[f"a{L}"] = x[:, -1].float()
            return (x,) + tuple(a[1:]) if L in patch else None
        return h

    for L in layers:
        mlps[L].gate_proj.register_forward_hook(gate_h(L))
        mlps[L].up_proj.register_forward_hook(up_h(L))
        mlps[L].down_proj.register_forward_pre_hook(down_pre(L))

    def fwd(ids, B=1):
        x = torch.tensor([ids] * B, device=dev)
        try:
            lg = hf(input_ids=x, logits_to_keep=1).logits[:, -1].float()
        except TypeError:
            lg = hf(input_ids=x).logits[:, -1].float()
        y, n = R.yn
        return (lg[:, y] - lg[:, n]), U.cap["h_final"]

    # =========================================================== damping
    if args.part == "damp":
        S = Path(args.scope)
        meta = json.loads((S / "meta.json").read_text())
        nat = np.load(S / "nat.npz")
        cut = meta["main_cut"]
        assert all(L > cut for L in layers)
        prompts = meta["prompts"][:args.limit] if args.limit else meta["prompts"]
        D_ = out / "damp"
        D_.mkdir(exist_ok=True)
        base = hf.get_submodule(U.prefix.rsplit(".", 1)[0])
        g_norm = base.norm(torch.ones(1, 1, R.cfg.hidden_size, device=dev,
                                      dtype=next(base.norm.parameters()).dtype))[0, 0].float()
        W = hf.get_output_embeddings().weight
        Wmean = W.float().mean(0)
        readout = lambda t: (W[t].float() - Wmean) * g_norm
        randtok = meta["randtok"][:5]
        delta = {"v": None}

        def cut_h(mod, a, o):
            if delta["v"] is None:
                return None
            hs = o[0] if isinstance(o, tuple) else o
            hs = hs.clone()
            hs[:, -1] = (hs[:, -1].float() + delta["v"]).to(hs.dtype)
            return (hs,) + tuple(o[1:]) if isinstance(o, tuple) else hs
        hf.get_submodule(f"{U.prefix}.{cut}").register_forward_hook(cut_h)
        ids_of = lambda p: tok(R.chat(p["text"]), add_special_tokens=False).input_ids if p["chat"] else tok(p["text"]).input_ids

        def directions(pi):
            top = nat["top"][pi]
            cats = ["yn", "ans"] + [f"cand{r}" for r in range(1, 6)] + [f"rtok{j}" for j in range(len(randtok))]
            V = [unit(wg), unit(readout(int(top[0])) - readout(int(top[1])))] + \
                [unit(readout(int(t))) for t in top[:5]] + [unit(readout(int(t))) for t in randtok]
            return cats, torch.stack(V)

        def push_run(ids, V, eps0, freeze=None):
            """+/- push along every row of V; returns gains (n,), per-layer neuron data."""
            jobs = [(k, s) for k in range(len(V)) for s in (1.0, -1.0)]
            res = {"gain": np.zeros(len(jobs), np.float32)}
            for L in layers:
                for nm in ("c", "cg", "cu"):
                    res[f"{nm}{L}"] = np.zeros((len(jobs), N), np.float32)
            B = args.batch
            for j0 in range(0, len(jobs), B - 1):
                ch = jobs[j0:j0 + B - 1]
                nb = len(ch) + 1
                dv = torch.zeros(nb, V.shape[1], device=dev)
                Dm = torch.zeros(nb, V.shape[1], device=dev)
                for r, (k, s) in enumerate(ch, start=1):
                    dv[r] = s * eps0 * V[k]
                    Dm[r] = V[k]
                size = torch.tensor([s * eps0 for k, s in ch], device=dev)
                delta["v"] = dv
                patch.clear()
                if freeze:
                    for L, idx in freeze.items():
                        patch[L] = ("ref", idx)
                _, hfin = fwd(ids, nb)
                delta["v"] = None
                patch.clear()
                down = (hfin[1:] - hfin[:1]) - dv[1:]
                sl = slice(j0, j0 + len(ch))
                res["gain"][sl] = ((down * Dm[1:]).sum(-1) / size).cpu().numpy()
                for L in layers:
                    wd = Dm[1:] @ Wd[L].float()                                     # (n, N) = W_down^T d
                    a, g, u = cap[f"a{L}"], cap[f"g{L}"], cap[f"u{L}"]
                    da = a[1:] - a[:1]
                    sg = torch.sigmoid(g[:1])
                    dsilu = sg * (1 + g[:1] * (1 - sg))                             # silu'(g)
                    res[f"c{L}"][sl] = (da * wd / size[:, None]).cpu().numpy()
                    res[f"cg{L}"][sl] = (dsilu * u[:1] * (g[1:] - g[:1]) * wd / size[:, None]).cpu().numpy()
                    res[f"cu{L}"][sl] = (F.silu(g[:1]) * (u[1:] - u[:1]) * wd / size[:, None]).cpu().numpy()
            # mean of + and - push
            out_ = {"gain": res["gain"].reshape(-1, 2).mean(1)}
            for key in res:
                if key != "gain":
                    out_[key] = res[key].reshape(len(V), 2, N).mean(1)
            return out_

        t00 = time.time()
        for pi, p in enumerate(prompts):
            pth = D_ / f"p{pi:03d}.npz"
            if pth.exists():
                continue
            ids = ids_of(p)
            cats, V = directions(pi)
            _, hfin = fwd(ids)
            nat_g = {L: cap[f"g{L}"][0].clone() for L in layers}
            nat_u = {L: cap[f"u{L}"][0].clone() for L in layers}
            eps0 = float(torch.sqrt((hfin[0] ** 2).mean() + U.eps)) / wgn
            r = push_run(ids, V, eps0)
            save = {"cats": np.array(cats), "gain": r["gain"], "eps0": eps0}
            for L in layers:
                save[f"c{L}"] = r[f"c{L}"].astype(np.float16)
                save[f"cg{L}"] = r[f"cg{L}"].astype(np.float16)
                save[f"cu{L}"] = r[f"cu{L}"].astype(np.float16)
                save[f"silu_g{L}"] = F.silu(nat_g[L]).cpu().numpy().astype(np.float16)
                save[f"u{L}"] = nat_u[L].cpu().numpy().astype(np.float16)
            np.savez(pth, **save)
            print(f"damp {pi + 1}/{len(prompts)} [{p['family']}] gains " +
                  " ".join(f"{c}:{g:+.2f}" for c, g in zip(cats[:4], r["gain"][:4])) +
                  f"  ({time.time() - t00:.0f}s)", flush=True)

        # ---- causal: freeze the top damping neurons (ranked on ans + cand1, all prompts)
        fpth = D_ / "freeze.json"
        prev = json.loads(fpth.read_text()) if fpth.exists() else {"conds": {}}
        if not prev.get("complete"):
            score = {L: np.zeros(N) for L in layers}
            for pi in range(len(prompts)):
                Z = np.load(D_ / f"p{pi:03d}.npz")
                cats = list(Z["cats"])
                for L in layers:
                    score[L] += Z[f"c{L}"][[cats.index("ans"), cats.index("cand1")]].astype(np.float64).sum(0)
            order = {L: np.argsort(score[L]) for L in layers}            # most negative first = strongest dampers
            rng = np.random.default_rng(0)
            conds = {f"top{k}": {L: order[L][:k] for L in layers} for k in Ks}
            conds["whole"] = {L: np.arange(N) for L in layers}
            conds[f"rand{max(Ks)}"] = {L: rng.choice(N, max(Ks), replace=False) for L in layers}
            for L in layers:                                             # each layer alone, top 128
                conds[f"top128_only{L}"] = {L: order[L][:128]}
            res = {"order": {str(L): order[L][:2048].tolist() for L in layers}, "conds": prev["conds"],
                   "cats": ["yn", "ans", "cand1", "cand3", "rtok0"]}
            for name, fr in conds.items():
                if name in res["conds"]:
                    continue
                t0 = time.time()
                frz = {L: torch.as_tensor(idx, device=dev, dtype=torch.long) for L, idx in fr.items()}
                gains = {}
                for pi, p in enumerate(prompts):
                    ids = ids_of(p)
                    cats, V = directions(pi)
                    keep = [cats.index(c) for c in ("yn", "ans", "cand1", "cand3", "rtok0")]
                    _, hfin = fwd(ids)
                    eps0 = float(torch.sqrt((hfin[0] ** 2).mean() + U.eps)) / wgn
                    r = push_run(ids, V[keep], eps0, freeze=frz)
                    gains[str(pi)] = r["gain"].tolist()
                res["conds"][name] = gains
                fpth.write_text(json.dumps(res))                         # saved after every condition (resumable)
                print(f"freeze {name}: {(time.time() - t0) / 60:.1f} min", flush=True)
            res["complete"] = True
            fpth.write_text(json.dumps(res))
        print("damp done", flush=True)
        return

    # =========================================================== give-back
    set_domain(args.domain)
    sel = json.loads(Path(args.selection).read_text())
    items = build_items(DOMAINS[args.domain]["pool"], 0, "orig", args.domain)
    by_id = {it["hadm_id"]: it for it in items}
    tests = [t for t in sel if sel[t] and t in items[0]["tests"]]
    if args.limit:
        sel = {t: v[:args.limit] for t, v in sel.items()}
    wording = {t: next(iter(items[0]["tests"][t]["pairs"])) for t in tests}
    ids_of = lambda s: tok(R.chat(s), add_special_tokens=False).input_ids
    gpth = out / f"give_{args.domain}.npz"

    def run1(text):
        m, hfin = fwd(ids_of(text))
        rms = torch.sqrt((hfin[0] ** 2).mean() + U.eps)
        return float(m[0]), {L: cap[f"a{L}"][0].clone() for L in layers}, rms

    if not gpth.exists():
        t0 = time.time()
        save = {}
        for t in tests:
            mB, cB = [], {L: [] for L in layers}
            mS = {s: [] for s in "PN"}
            cS = {s: {L: [] for L in layers} for s in "PN"}
            aS = {s: {L: [] for L in layers} for s in "PN"}
            for h in sel[t]:
                T = by_id[h]["tests"][t]
                m, a, rms = run1(T["B"])
                mB.append(m)
                for L in layers:
                    cB[L].append((a[L] * read_wg[L] / rms).cpu().numpy())
                for s in "PN":
                    m, a, rms = run1(T["pairs"][wording[t]][s])
                    mS[s].append(m)
                    for L in layers:
                        cS[s][L].append((a[L] * read_wg[L] / rms).cpu().numpy())
                        aS[s][L].append(a[L].cpu().numpy())
            save[f"mB|{t}"] = np.array(mB)
            for L in layers:
                save[f"slopeB|{t}|{L}"] = vslope(mB, np.stack(cB[L])).astype(np.float32)
            for s in "PN":
                save[f"mS|{t}|{s}"] = np.array(mS[s])
                for L in layers:
                    C = np.stack(cS[s][L])
                    save[f"slopeS|{t}|{s}|{L}"] = vslope(mB, C).astype(np.float32)
                    save[f"meanS|{t}|{s}|{L}"] = C.mean(0).astype(np.float32)
                    save[f"amean|{t}|{s}|{L}"] = np.stack(aS[s][L]).mean(0).astype(np.float32)
            print(f"give {t}: {len(sel[t])} patients, {(time.time() - t0) / 60:.1f} min", flush=True)
        np.savez(gpth, **save)
        (out / f"give_{args.domain}.json").write_text(json.dumps({"tests": tests, "wording": wording, "layers": layers}))
    G = np.load(gpth)

    # ---- causal: patient-mean patch
    ppth = out / f"give_{args.domain}_patch.json"
    prev = json.loads(ppth.read_text()) if ppth.exists() else {"conds": {}}
    if prev.get("complete"):
        print("give done", flush=True)
        return
    score = {L: np.median(np.stack([G[f"slopeS|{t}|{s}|{L}"] for t in tests for s in "PN"]), 0) for L in layers}
    order = {L: np.argsort(-score[L]) for L in layers}                     # largest positive slope first
    rng = np.random.default_rng(0)
    conds = {f"top{k}": {L: order[L][:k] for L in layers} for k in Ks}
    conds[f"rand{max(Ks)}"] = {L: rng.choice(N, max(Ks), replace=False) for L in layers}
    conds["whole"] = {L: np.arange(N) for L in layers}
    fz = out / "damp" / "freeze.json"
    if fz.exists():                                                         # the top damping neurons, same K
        dord = json.loads(fz.read_text())["order"]
        for k in Ks:
            conds[f"damptop{k}"] = {L: np.array(dord[str(L)][:k]) for L in layers}
    res = {"order": {str(L): order[L][:2048].tolist() for L in layers}, "conds": prev["conds"]}
    for name, spec in conds.items():
        if name in res["conds"]:
            continue
        t0 = time.time()
        ms = {}
        for t in tests:
            for s in "PN":
                vals = {L: torch.as_tensor(G[f"amean|{t}|{s}|{L}"][idx], device=dev) for L, idx in spec.items()}
                idxs = {L: torch.as_tensor(idx, device=dev, dtype=torch.long) for L, idx in spec.items()}
                out_m = []
                for h in sel[t]:
                    patch.clear()
                    for L in spec:
                        patch[L] = ("val", idxs[L], vals[L])
                    out_m.append(run1(by_id[h]["tests"][t]["pairs"][wording[t]][s])[0])
                patch.clear()
                ms[f"{t}|{s}"] = out_m
        res["conds"][name] = ms
        tmp = ppth.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(res))
        tmp.replace(ppth)
        print(f"give patch {name}: {(time.time() - t0) / 60:.1f} min", flush=True)
    res["complete"] = True
    tmp = ppth.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(res))
    tmp.replace(ppth)
    print("give done", flush=True)


if __name__ == "__main__":
    main()
