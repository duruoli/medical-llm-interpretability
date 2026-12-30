"""Scope of the late damping (PLAN_attractor §3.1.3): which directions do the late layers push back on?

So far the damping was measured along ONE direction, Yes - No (check 5, experiment A): a push of x at the output of
layer --cut is answered by about -0.85 x from the downstream blocks (Qwen). Here the same measurement is repeated for
many directions and many kinds of prompt, at the last position (where the next token is predicted).

For each prompt and each direction d (unit vector in the residual stream) we add  s * mag * eps0 * d  at the last
position at the output of decoder layer `cut`  (s = +/-1, mag in --mags; eps0 = 1 Yes-No logit-equivalent of this
prompt, rms(h_final) / |wg|, the size of check 5's mean push) and record
    gain(d)   = d . (h_final change - injected vector) / (mag * eps0)   (downstream change along d, per unit pushed;
                                                                         -0.85 = 85% pushed back, 0 = untouched)
    per block: the same with one downstream block's output change   (sums to gain)
    D         = the full downstream change vector (main cut, mag 1, both signs; fp16) -> cross-talk in the report
Every batch holds one copy of the prompt without an edit; every change is taken against it (same numerics).

Direction categories (one set per prompt; 'pca' per cut):
  yn       Yes - No readout (wg); on yes/no prompts this is the answer direction of check 5 (sanity check)
  ans      this prompt's own answer: readout(top-1 token) - readout(top-2 token)
  cand     single-token readouts of this prompt's top-20 tokens (rank 1..20); readout(t) = (W_U[t] - mean_t' W_U[t']) * g_final
  common   40 common English words, single-token readouts (the natural rank of each is stored -> filter rank > 50)
  randtok  40 random alphabetic vocabulary tokens (fixed per model)
  other    the 'ans' directions of 10 prompts from OTHER families (is a direction damped only where it is the answer?)
  rand     30 random isotropic directions (fixed per model)
  pca      top 20 principal directions of the natural residual at `cut` over all prompts (what varies most there)

Prompts: data/scope_prompts.json (60 hand-written: fact / qa / arith / mc / code / open), plus yes/no prompts from the
general pool (6 situations x tests source, data x {no result, positive, negative}, first wording) and the abdominal pool
(4 patients x ct_appendix, lipase x {B, P, N}).

  python -u -m harness.damper_scope --model Qwen/Qwen3.5-9B --out /projects/p53430/medllm/attractor_gen/scope/qwen35
  python -u -m harness.damper_scope --model meta-llama/Llama-3.1-8B-Instruct --out .../scope/llama
  smoke: --limit 3 --smoke (few directions)
Output: <out>/meta.json, nat.npz (pass 1), p<idx>.npz per prompt (resumable). Report: results/attractor/scripts/scope_report.py
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

from harness.attractor_units import Units
from harness.diagnose import Runner, build_items

DEFAULT_CUTS = {"Qwen/Qwen3.5-9B": [19, 23, 27], "meta-llama/Llama-3.1-8B-Instruct": [21, 25, 29]}
COMMON = [" the", " house", " water", " run", " blue", " city", " time", " people", " good", " small", " car", " book",
          " tree", " music", " night", " food", " school", " money", " light", " friend", " river", " table", " green",
          " story", " work", " dog", " window", " road", " paper", " happy", " cold", " stone", " bird", " door",
          " game", " hand", " street", " child", " market", " garden"]


def yesno_prompts():
    out = []
    gen = build_items("data/general_pool.jsonl", 0, "orig", "general")
    for it in gen[::40][:6]:                                    # 6 different situations
        for t in ("source", "data"):
            T = it["tests"][t]
            w = next(iter(T["pairs"]))
            out += [{"family": "yn_gen_B", "chat": True, "text": T["B"]},
                    {"family": "yn_gen_P", "chat": True, "text": T["pairs"][w]["P"]},
                    {"family": "yn_gen_N", "chat": True, "text": T["pairs"][w]["N"]}]
    abd = build_items("data/sigmoid_pool.jsonl", 0, "orig", "abd")
    picked = [it for it in abd if "ct_appendix" in it["tests"] and "lipase" in it["tests"]][::10][:4]
    for it in picked:
        for t in ("ct_appendix", "lipase"):
            T = it["tests"][t]
            w = next(iter(T["pairs"]))
            out += [{"family": "yn_abd_B", "chat": True, "text": T["B"]},
                    {"family": "yn_abd_P", "chat": True, "text": T["pairs"][w]["P"]},
                    {"family": "yn_abd_N", "chat": True, "text": T["pairs"][w]["N"]}]
    return out


def unit(v):
    return v / (v.norm() + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cuts", default="", help="comma list; the last one is the main cut (default per model)")
    ap.add_argument("--mags", default="1,3", help="push sizes at the main cut, in Yes-No logit-equivalents")
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0, help="first N prompts of each source (smoke)")
    ap.add_argument("--smoke", action="store_true", help="few directions per category")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    hand = json.loads(Path("data/scope_prompts.json").read_text())
    yn = yesno_prompts()
    if args.limit:
        fams = {}
        for p in hand + yn:
            fams.setdefault(p["family"], []).append(p)
        prompts = [p for f in fams.values() for p in f[:args.limit]]
    else:
        prompts = hand + yn

    R = Runner(args.model, args.device, 1)
    U = Units(R, [])
    hf, dev, d = R.hf, R.device, R.cfg.hidden_size
    nL = R.cfg.num_hidden_layers
    cuts = [int(c) for c in args.cuts.split(",")] if args.cuts else DEFAULT_CUTS.get(args.model, [nL - 13, nL - 9, nL - 5])
    main_cut = cuts[-1]
    mags = [float(m) for m in args.mags.split(",")]
    K = 3 if args.smoke else 1                                    # shrink factor for the smoke run

    # ---------------- readout vectors
    base = hf.get_submodule(U.prefix.rsplit(".", 1)[0])
    with torch.no_grad():
        g = base.norm(torch.ones(1, 1, d, device=dev, dtype=next(base.norm.parameters()).dtype))[0, 0].float()
        W = hf.get_output_embeddings().weight
        Wmean = W.float().mean(0)
    readout = lambda t: (W[t].float() - Wmean) * g                # (d,) or (k, d)
    wg = U.wg.float()
    wgn = float(wg.norm())
    tok = R.tok
    common = []
    for s in COMMON[:len(COMMON) // K]:
        e = tok(s, add_special_tokens=False).input_ids
        if len(e) == 1:
            common.append(e[0])
    vocab = tok.convert_ids_to_tokens(list(range(min(len(tok), W.shape[0]))))
    alpha = [i for i, s in enumerate(vocab) if s and re.fullmatch(r"(Ġ|▁)?[A-Za-z]{3,}", s)]
    randtok = sorted(np.random.default_rng(1).choice(alpha, 40 // K, replace=False).tolist())
    Rnd = torch.tensor(np.random.default_rng(2).standard_normal((30 // K, d)), dtype=torch.float32, device=dev)
    Rnd = Rnd / Rnd.norm(dim=1, keepdim=True)

    def ids_of(p):
        return tok(R.chat(p["text"]), add_special_tokens=False).input_ids if p["chat"] else tok(p["text"]).input_ids

    # ---------------- hooks
    layers = {L: hf.get_submodule(f"{U.prefix}.{L}") for L in range(nL)}
    state = {"delta": {}, "cap": None, "dirs": None, "proj": {}}

    def lhook(L):
        def h(mod, a, o):
            hs = o[0] if isinstance(o, tuple) else o
            if state["cap"] is not None:
                state["cap"][L] = hs[0, -1].float().cpu()
            dl = state["delta"].get(L)
            if dl is None:
                return None
            hs = hs.clone()
            hs[:, -1] = (hs[:, -1].float() + dl).to(hs.dtype)
            return (hs,) + tuple(o[1:]) if isinstance(o, tuple) else hs
        return h

    for L in cuts:
        layers[L].register_forward_hook(lhook(L))
    blocks = []
    for L in range(min(cuts) + 1, nL):
        lay = layers[L]
        att = next(getattr(lay, s) for s in ("self_attn", "linear_attn", "attn", "mixer") if hasattr(lay, s))
        for nm, mod in ((f"a{L}", att), (f"m{L}", lay.mlp)):
            blocks.append(nm)

            def bh(mod, a, o, nm=nm):
                if state["dirs"] is None:
                    return
                x = o[0] if isinstance(o, tuple) else o
                state["proj"][nm] = (x[:, -1].float() * state["dirs"]).sum(-1)
            mod.register_forward_hook(bh)

    @torch.no_grad()
    def forward(ids, B):
        x = torch.tensor([ids] * B, device=dev)
        try:
            lg = hf(input_ids=x, logits_to_keep=1).logits[:, -1].float()
        except TypeError:
            lg = hf(input_ids=x).logits[:, -1].float()
        return lg, U.cap["h_final"]                                # (B, V), (B, d)

    # ---------------- pass 1: natural run of every prompt
    npth = out / "nat.npz"
    if npth.exists():
        Z = np.load(npth)
        top, xcut = Z["top"], {L: Z[f"x{L}"] for L in cuts}
    else:
        t0 = time.time()
        top, xcut = [], {L: [] for L in cuts}
        for p in prompts:
            state["cap"] = {}
            lg, _ = forward(ids_of(p), 1)
            top.append(torch.topk(lg[0], 50).indices.cpu().numpy())
            for L in cuts:
                xcut[L].append(state["cap"][L].numpy())
            state["cap"] = None
        top = np.stack(top)
        xcut = {L: np.stack(v) for L, v in xcut.items()}
        np.savez(npth, top=top, **{f"x{L}": v for L, v in xcut.items()})
        print(f"pass 1: {len(prompts)} prompts, {(time.time() - t0) / 60:.1f} min", flush=True)
    pca = {}
    for L in cuts:
        Xc = xcut[L] - xcut[L].mean(0)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        pca[L] = torch.tensor(Vt[:20 // K], dtype=torch.float32, device=dev)
    ans_dirs = torch.stack([unit(readout(int(t[0])) - readout(int(t[1]))) for t in top])   # (P, d)

    meta = {"model": args.model, "cuts": cuts, "main_cut": main_cut, "mags": mags, "blocks": blocks,
            "prompts": prompts, "common": common, "randtok": randtok,
            "top_tokens": [[tok.decode([int(i)]) for i in t[:5]] for t in top]}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))

    # ---------------- pass 2: injections
    fam = [p["family"] for p in prompts]
    for pi, p in enumerate(prompts):
        pth = out / f"p{pi:03d}.npz"
        if pth.exists():
            continue
        t0 = time.time()
        ids = ids_of(p)
        t5 = [int(t) for t in top[pi][:20 // K]]
        others = [j for j in range(len(prompts)) if fam[j].split("_")[0] != fam[pi].split("_")[0]]
        others = np.random.default_rng(100 + pi).choice(others, min(10 // K, len(others)), replace=False).tolist()
        cat, dirs, toks = [], [], []

        def add(c, v, t=-1):
            cat.append(c); dirs.append(unit(v)); toks.append(t)
        add("yn", wg)
        add("ans", ans_dirs[pi])
        for t in t5:
            add("cand", readout(t), t)
        for t in common:
            add("common", readout(t), t)
        for t in randtok:
            add("randtok", readout(t), t)
        for j in others:
            add("other", ans_dirs[j], j)
        for v in Rnd:
            add("rand", v)
        n_shared = len(dirs)
        V = torch.stack(dirs)                                      # shared over cuts
        # natural rank of every token direction (rank > 50 -> 999)
        rank = [int(np.where(top[pi] == t)[0][0]) + 1 if t >= 0 and c != "other" and t in top[pi] else 999
                for c, t in zip(cat, toks)]

        # natural rms of h_final -> eps0
        lg, hfin = forward(ids, 1)
        rms = float(torch.sqrt((hfin[0] ** 2).mean() + U.eps))
        eps0 = rms / wgn

        # job list: (cut, dir index into Vc, sign, mag)
        jobs, Vcut = [], {}
        for L in cuts:
            Vcut[L] = torch.cat([V, pca[L]])
            for k in range(len(Vcut[L])):
                for m in (mags if L == main_cut else mags[:1]):
                    for s in (1.0, -1.0):
                        jobs.append((L, k, s, m))
        gain = np.zeros(len(jobs), np.float32)
        bgain = np.zeros((len(jobs), len(blocks)), np.float32)
        Dmain = {}
        B = args.batch
        for j0 in range(0, len(jobs), B - 1):
            chunk = jobs[j0:j0 + B - 1]
            nb = len(chunk) + 1
            deltas = {L: torch.zeros(nb, d, device=dev) for L in cuts}
            D = torch.zeros(nb, d, device=dev)
            for r, (L, k, s, m) in enumerate(chunk, start=1):
                deltas[L][r] = s * m * eps0 * Vcut[L][k]
                D[r] = Vcut[L][k]
            state["delta"], state["dirs"], state["proj"] = deltas, D, {}
            _, hf_ = forward(ids, nb)
            state["delta"], state["dirs"] = {}, None
            dh = hf_[1:] - hf_[:1]                                 # (n, d) change of h_final
            inj = torch.stack([deltas[L][r] for r, (L, k, s, m) in enumerate(chunk, start=1)])
            down = dh - inj
            size = torch.tensor([s * m * eps0 for (L, k, s, m) in chunk], device=dev)
            gain[j0:j0 + len(chunk)] = ((down * D[1:]).sum(-1) / size).cpu().numpy()
            bg = torch.stack([(state["proj"][nm][1:] - state["proj"][nm][:1]) for nm in blocks], 1) / size[:, None]
            # a block upstream of this job's cut cannot respond; zero it (numerical noise only)
            for r, (L, k, s, m) in enumerate(chunk):
                for bi, nm in enumerate(blocks):
                    if int(nm[1:]) <= L:
                        bg[r, bi] = 0.0
                if L == main_cut and m == mags[0]:
                    Dmain[(k, s)] = down[r].half().cpu().numpy()
            bgain[j0:j0 + len(chunk)] = bg.cpu().numpy()
        J = np.array([(cuts.index(L), k, s, m) for (L, k, s, m) in jobs], np.float32)
        nk = len(Vcut[main_cut])
        Dp = np.stack([Dmain[(k, 1.0)] for k in range(nk)])
        Dm = np.stack([Dmain[(k, -1.0)] for k in range(nk)])
        tmp = pth.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, jobs=J, gain=gain, bgain=bgain, D_plus=Dp, D_minus=Dm,
                 V_main=Vcut[main_cut].half().cpu().numpy(), cat=np.array(cat + ["pca"] * len(pca[main_cut])),
                 tok=np.array(toks + [-1] * len(pca[main_cut])), rank=np.array(rank + [999] * len(pca[main_cut])),
                 eps0=eps0, n_shared=n_shared, n_tok=len(ids))
        tmp.replace(pth)
        print(f"prompt {pi + 1}/{len(prompts)} [{p['family']}] {len(ids)} tok, {len(jobs)} pushes, "
              f"{time.time() - t0:.0f}s; yn gain at main cut {gain[[i for i, j in enumerate(jobs) if j[0] == main_cut and j[1] == 0 and j[3] == mags[0]]].round(2)}",
              flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
