"""Qwen3.5-9B: does "unlikely" OVERWRITE the start in the linear-attention memory of layers 14-18? (PLAN_attractor §3.6.9)

§3.6.8: the start is read from the disease name in the result line; it reaches the answer under "X is likely" and not under
"X is unlikely", although the name's own inputs are identical in both. Layers 14, 16, 17, 18 are gated delta-rule linear
attention: one memory S per head (key dim x value dim), updated token by token as
    S <- decay * S (I - beta k k^T) + beta v k^T
so a new write can erase what an earlier token stored under a similar key.

Here S is read (prefix forward with the cache on) at: the end of the disease name (before the verdict, the same in both
lines), after the verdict word, after the full stop, and at the last token. Within each disease, patient part of S =
S minus its mean over the patients. Two quantities per layer (12, 13 as references, 14, 16, 17, 18):
  kept   = regression of the patient part after the token on the patient part at the name (1 = all kept, 0 = erased)
  kept_s = the same for the part of S that tracks S0 (the start direction): <d_after, d_name> / |d_name|^2
Written before the run
  overwrite   after the verdict word, kept_s under "unlikely" is at most half of that under "likely" in layers 14-18
  no          kept_s similar (ratio 0.8-1.25) -> the memory still holds the start; the difference is in what reads it
  reference   layers 12-13 should show no such gap if the gap is specific to 14-18
Limits: S at a later token also contains what that token added; kept_s at the last token mixes both.

  python -m harness.state_test --out <dir> [--per 25] [--limit 2]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from harness.origin_test import line_text, pick
from harness.scope_test import ASK, history, prompt

LAYERS = (12, 13, 14, 16, 17, 18)
POS = ("name", "verdict", "dot", "end")
LINE = {"yes": "own_yes", "no": "own_no"}


def run(a, items, out):
    import torch
    from harness.diagnose import Runner
    R = Runner(a.model, a.device, 1)
    obs = pick(json.loads(Path(a.margins).read_text()), a.per)
    if a.limit:
        obs = [o for q in ASK for o in [x for x in obs if x[0] == q][:a.limit]]

    def ends(text, q):
        full = R.chat(text)
        enc = R.tok(full, add_special_tokens=False, return_offsets_mapping=True)
        l0 = full.rindex("New test result:\n")
        n1 = full.index(ASK[q].capitalize(), l0) + len(ASK[q])
        v1 = full.index(".", full.index("likely", n1))
        last = lambda c: max(j for j, (u, _) in enumerate(enc.offset_mapping) if u < c)
        return enc.input_ids, {"name": last(n1), "verdict": last(v1), "dot": last(v1 + 1), "end": len(enc.input_ids) - 1}

    @torch.no_grad()
    def states(ids, p):
        o = R.hf(input_ids=torch.tensor([ids[:p + 1]], device=R.device), use_cache=True, logits_to_keep=1)
        c = o.past_key_values
        out = []
        for L in LAYERS:
            s = c.layers[L].recurrent_states
            s = s[0] if isinstance(s, (list, tuple, dict)) else s
            out.append(s.float().flatten())
        return torch.cat(out)
    sizes = None
    res, t0 = {}, time.time()
    for q in ASK:
        pats = [i for k, i in obs if k == q]
        X, S0 = [], []
        for i in pats:
            h = history(items[i]["tests"]["ct_appendix"]["B"])
            S0.append(R.margins([prompt(h, line_text(q, "pending"), q)])[0]["m"])
            row = []
            for v, x in LINE.items():
                ids, E = ends(prompt(h, line_text(q, x), q), q)
                for ps in POS:
                    if v == "no" and ps == "name":
                        continue
                    row.append(states(ids, E[ps]).to(torch.float16).cpu())
            X.append(torch.stack(row))
            if sizes is None:
                c = R.hf(input_ids=torch.tensor([ids[:5]], device=R.device), use_cache=True, logits_to_keep=1).past_key_values
                sizes = [int(np.prod((c.layers[L].recurrent_states[0] if isinstance(c.layers[L].recurrent_states, (list, tuple, dict)) else c.layers[L].recurrent_states).shape)) for L in LAYERS]
        X = torch.stack(X)                                     # patients x 7 states x all layers
        res[q] = {"S0": S0, "pats": pats, "gram": {}}
        off = np.cumsum([0] + sizes)
        for li, L in enumerate(LAYERS):
            Z = X[:, :, off[li]:off[li + 1]].to(R.device).float()
            Z = Z - Z.mean(0, keepdim=True)                     # patient part, per state
            F = Z.reshape(-1, Z.shape[-1])
            res[q]["gram"][L] = (F @ F.T).cpu().numpy().tolist()
        print(f"{q}: {len(pats)} patients  {time.time() - t0:.0f}s", flush=True)
    (out / "grams.json").write_text(json.dumps({"layers": LAYERS, "states": ["name"] + [f"{v}|{p}" for v in LINE for p in POS if p != "name"], "res": res}))


def analyse(out):
    D = json.loads((out / "grams.json").read_text())
    names, res = D["states"], D["res"]
    ix = {n: j for j, n in enumerate(names)}
    k = len(names)
    L_ = [f"Patient part of the linear-attention memory S, kept from the end of the disease name (1 = kept, 0 = erased). "
          f"{sum(len(r['pats']) for r in res.values())} patients, {len(res)} diseases.",
          "kept   = regression of the patient part on the one at the name;  kept_s = same for the part that tracks S0",
          "size   = |patient part| / |patient part at the name|"]
    rng = np.random.default_rng(0)
    for L in D["layers"]:
        L_.append(f"\nlayer {L}")
        L_.append(f"  {'state':14s}{'kept':>8s}{'kept_s':>24s}{'size':>8s}")
        for n in names[1:]:
            def stat(w):
                a = b = c = d = e = 0.
                for q, r in res.items():
                    G = np.array(r["gram"][str(L)])
                    P = len(r["pats"])
                    G = G.reshape(P, k, P, k)
                    s0 = np.array(r["S0"]) - np.mean(r["S0"])
                    ww = w[q]
                    a += sum(ww[i] * G[i, ix[n], i, 0] for i in range(P))
                    b += sum(ww[i] * G[i, 0, i, 0] for i in range(P))
                    e += sum(ww[i] * G[i, ix[n], i, ix[n]] for i in range(P))
                    cw = ww * s0
                    c += cw @ G[:, ix[n], :, 0] @ cw
                    d += cw @ G[:, 0, :, 0] @ cw
                return a / b, c / d, np.sqrt(e / b)
            w1 = {q: np.ones(len(r["pats"])) for q, r in res.items()}
            v = stat(w1)
            B = [stat({q: np.bincount(rng.integers(0, len(r["pats"]), len(r["pats"])), minlength=len(r["pats"])).astype(float) for q, r in res.items()}) for _ in range(300)]
            lo, hi = np.percentile([b[1] for b in B], [2.5, 97.5])
            L_.append(f"  {n:14s}{v[0]:+8.2f}{f'{v[1]:+.2f} [{lo:+.2f},{hi:+.2f}]':>24s}{v[2]:8.2f}")
    print("\n".join(L_))
    (out / "REPORT.txt").write_text("\n".join(L_) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--margins", default="results/attractor/scope_qwen35/margins.json")
    ap.add_argument("--out", default="results/attractor/state_qwen35")
    ap.add_argument("--pool", default="data/sigmoid_pool.jsonl")
    ap.add_argument("--per", type=int, default=25)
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
