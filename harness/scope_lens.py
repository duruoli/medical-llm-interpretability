"""Logit lens at the damper-scope cuts (PLAN_attractor §3.1.3 follow-up).

For every prompt of a harness/damper_scope.py run: natural forward; at the last position read the residual at each cut
through the final norm + unembedding (logit lens), and the final logits. Saves, for every token direction of the scope
run (categories cand / common / randtok), its lens logit and lens rank at each cut and its final logit and rank, plus
top-20 overlap between each cut and the final output. Logits are centred (minus the mean over the vocabulary), like
the scope readouts.

  python -u -m harness.scope_lens --scope /projects/p53430/medllm/attractor_gen/scope/qwen35
Output: <scope>/lens.npz ; analysis: results/attractor/scripts/scope_lens_report.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from harness.attractor_units import Units
from harness.diagnose import Runner


def ranks(v):
    order = torch.argsort(v, descending=True)
    r = torch.empty_like(order)
    r[order] = torch.arange(1, len(v) + 1, device=v.device)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", required=True)
    ap.add_argument("--extra", default="", help="extra layers to lens (e.g. the input side of m30/m31); -> lens_x.npz")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    S = Path(args.scope)
    meta = json.loads((S / "meta.json").read_text())
    cuts = meta["cuts"]
    if args.extra:
        cuts = [int(x) for x in args.extra.split(",")]
    R = Runner(meta["model"], args.device, 1)
    U = Units(R, [])
    hf, tok = R.hf, R.tok
    base = hf.get_submodule(U.prefix.rsplit(".", 1)[0])
    W = hf.get_output_embeddings().weight
    cap = {}
    for L in cuts:
        def h(mod, a, o, L=L):
            hs = o[0] if isinstance(o, tuple) else o
            cap[L] = hs[:, -1:].detach()
        hf.get_submodule(f"{U.prefix}.{L}").register_forward_hook(h)

    def logits_of(x):                                   # x (1, 1, d) residual -> centred logits (V,)
        lg = (base.norm(x)[0, 0].float() @ W.float().T)
        return lg - lg.mean()

    out = {k: [] for k in ["pi", "k", "cat", "final_logit", "final_rank"] +
           [f"lens_logit_{L}" for L in cuts] + [f"lens_rank_{L}" for L in cuts]}
    ov = {f"top20_overlap_{L}": [] for L in cuts}
    ov.update({f"final_top1_rank_at_{L}": [] for L in cuts})
    for pi, p in enumerate(meta["prompts"]):
        f = S / f"p{pi:03d}.npz"
        if not f.exists():
            continue
        Z = np.load(f)
        ids = tok(R.chat(p["text"]), add_special_tokens=False).input_ids if p["chat"] else tok(p["text"]).input_ids
        x = torch.tensor([ids], device=R.device)
        try:
            lg = hf(input_ids=x, logits_to_keep=1).logits[0, -1].float()
        except TypeError:
            lg = hf(input_ids=x).logits[0, -1].float()
        lg = lg - lg.mean()
        fr = ranks(lg)
        lens = {L: logits_of(cap[L]) for L in cuts}
        lr = {L: ranks(lens[L]) for L in cuts}
        top_f = set(torch.topk(lg, 20).indices.tolist())
        t1 = int(torch.argmax(lg))
        for L in cuts:
            ov[f"top20_overlap_{L}"].append(len(top_f & set(torch.topk(lens[L], 20).indices.tolist())) / 20)
            ov[f"final_top1_rank_at_{L}"].append(int(lr[L][t1]))
        cat, tk = Z["cat"], Z["tok"]
        for k in range(len(cat)):
            if cat[k] not in ("cand", "common", "randtok") or tk[k] < 0:
                continue
            t = int(tk[k])
            out["pi"].append(pi); out["k"].append(k); out["cat"].append(str(cat[k]))
            out["final_logit"].append(float(lg[t])); out["final_rank"].append(int(fr[t]))
            for L in cuts:
                out[f"lens_logit_{L}"].append(float(lens[L][t])); out[f"lens_rank_{L}"].append(int(lr[L][t]))
        print(f"{pi + 1}/{len(meta['prompts'])} overlap " +
              " ".join(f"{L}:{ov[f'top20_overlap_{L}'][-1]:.2f}" for L in cuts), flush=True)
    np.savez(S / ("lens_x.npz" if args.extra else "lens.npz"), **{k: np.array(v) for k, v in out.items()}, **{k: np.array(v) for k, v in ov.items()})
    print("done", flush=True)


if __name__ == "__main__":
    main()
