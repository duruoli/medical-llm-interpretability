"""Does the Llama pull-fix edit's gate fire outside medicine? CPU-light, a few hundred forward passes.

The Llama FINAL edit repurposes two MLP neurons of layer 18 (5312 for positive results, 3805 for negative ones).
Each neuron's gate row was fitted to be about +6 at the answer position of a prompt with a test result and strongly
negative everywhere else, so silu(gate) * up is ~0 unless a result is present. On the general yes/no pool the edit
changed nothing. This reads both neurons at the answer position, with the edit applied, on:
  abd      abdominal cases (the edit was fitted on these)        -> should fire
  echo     cardiac / chest cases (edit lowered the pull there)    -> should fire
  general  everyday yes/no questions with generic evidence        -> fires or not?
for B (no result / no evidence), P and N prompts. Prints medians of the gate pre-activation and of the neuron's
output value. Only numbers are printed (the medical pools hold MIMIC text).

  python -m harness.gate_check_llama --edit <FINAL.pt> [--n 15]
"""
import argparse
import json

import numpy as np
import torch
import torch.nn.functional as Fn

from harness.core import Model, load_edit

NEURONS = {"P-gate 5312": 5312, "N-gate 3805": 3805}
LAYER = 18


def items_for(name, n):
    if name == "abd":
        from harness.diagnose import build_items
        return build_items("data/sigmoid_pool.jsonl", n, "orig", "abd")
    path = {"echo": "data/echo_pool.jsonl", "general": "data/general_omit_pool.jsonl"}[name]
    rows = [json.loads(l) for l in open(path)]
    return rows[:: max(1, len(rows) // n)][:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--edit", required=True)
    ap.add_argument("--n", type=int, default=15, help="cases per pool")
    ap.add_argument("--wordings", type=int, default=2, help="wordings per test")
    a = ap.parse_args()
    M = Model(a.model)
    M.apply(load_edit(a.edit), 1.0)
    mlp = M.hf.get_submodule(M.layer_module(LAYER, "mlp"))
    idx = torch.tensor(list(NEURONS.values()), device=M.device)
    cap = {}
    hooks = [mlp.gate_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("g", o[0, -1, idx].float().cpu())),
             mlp.up_proj.register_forward_hook(lambda m, i, o: cap.__setitem__("u", o[0, -1, idx].float().cpu()))]
    out = {}
    try:
        for pool in ("abd", "echo", "general"):
            rec = {v: [] for v in "BPN"}
            for it in items_for(pool, a.n):
                for t, spec in it["tests"].items():
                    prompts = [("B", spec["B"])]
                    for w in list(spec["pairs"])[: a.wordings]:
                        prompts += [("P", spec["pairs"][w]["P"]), ("N", spec["pairs"][w]["N"])]
                    for v, text in prompts:
                        M.yesno(M.ids(text))
                        g, u = cap["g"], cap["u"]
                        rec[v].append(torch.stack([g, Fn.silu(g) * u]).numpy())      # [2, neurons]
            out[pool] = {v: np.stack(r) for v, r in rec.items()}
    finally:
        for h in hooks:
            h.remove()
    print(f"Layer {LAYER} neurons at the answer position, edit applied ({a.edit}). Median [10th, 90th percentile].")
    print("gate = pre-activation (fitted ~ +6 where the neuron should act); value = silu(gate) * up.\n")
    for k, name in enumerate(NEURONS):
        print(f"== {name}")
        print(f"   {'pool':8s} {'prompt':6s} {'n':>4s}   {'gate':>24s}   {'value':>24s}   share gate > 0")
        for pool, rec in out.items():
            for v in "BPN":
                x = rec[v]
                g, val = x[:, 0, k], x[:, 1, k]
                q = lambda z: f"{np.median(z):+7.2f} [{np.percentile(z, 10):+6.2f}, {np.percentile(z, 90):+6.2f}]"
                print(f"   {pool:8s} {v:6s} {len(x):4d}   {q(g):>24s}   {q(val):>24s}   {np.mean(g > 0):.2f}")
        print()


if __name__ == "__main__":
    main()
