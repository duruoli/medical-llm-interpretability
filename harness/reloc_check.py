"""Check of origin_test (PLAN §3.6.1): does taking the attention outputs (layers 0-11) on the question's disease name from a
donor prompt remove the start only because the donor was judged elsewhere (at the result line), not because the start is lost?
Decisive donor: name_ordered ("... was ordered to evaluate for acute appendicitis."), which itself keeps 0.90 of the start.
If the swap from it removes the start as much as the swap from own_no, origin_test's drop at layers 7-11 is relocation, not loss."""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from harness.origin_test import pick
from harness.scope_test import ASK, history, kfit, prompt
from harness.trigger_test import trig_lines

TARGETS, LAST = ("pending", "other_no"), 11
DONORS = ("own_no", "own_yes", "name_ordered", "name_pend", "organ_normal", "kidney_normal")

ap = argparse.ArgumentParser()
ap.add_argument("--margins", default="results/attractor/scope_qwen35/margins.json")
ap.add_argument("--out", default="results/attractor/trigger_qwen35")
ap.add_argument("--analyse-only", action="store_true")
a = ap.parse_args()
f = Path(a.out) / "reloc.jsonl"
if not a.analyse_only:
    import torch
    from harness.diagnose import Runner, build_items
    items, R = build_items("data/sigmoid_pool.jsonl", 0), Runner("Qwen/Qwen3.5-9B", "cuda", 1)
    st = {"n": 0, "save": None, "put": None}

    def hook(L):
        def g(m, args, o):
            h = o[0] if isinstance(o, tuple) else o
            if st["save"] is not None:
                st["save"][L] = h[0, -st["n"]:].clone()
            if st["put"] is None or L > LAST:
                return None
            ix, d = st["put"]
            h = h.clone()
            h[0, -st["n"]:][ix] = d[L][ix]
            return (h, *o[1:]) if isinstance(o, tuple) else h
        return g
    for n, m in R.hf.named_modules():
        if "visual" not in n and (k := re.fullmatch(r".*\.layers\.(\d+)\.(self_attn|linear_attn)", n)):
            m.register_forward_hook(hook(int(k[1])))
    t0 = time.time()
    with f.open("w") as fh:
        for c, (q, i) in enumerate(pick(json.loads(Path(a.margins).read_text()), 25), 1):
            h, T = history(items[i]["tests"]["ct_appendix"]["B"]), trig_lines(q)
            D, row = {}, {"q": q, "i": i, "base": {}, "swap": {}}
            for x in {*TARGETS, *DONORS}:
                full = R.chat(prompt(h, T[x], q))
                off = R.tok(full, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
                s = full.rindex("Does this patient have ")
                n0 = full.index(ASK[q], s)
                off = [(u, v) for u, v in off if u >= s]
                ix = torch.tensor([k for k, (u, v) in enumerate(off) if v > n0 and u < n0 + len(ASK[q])], device=R.device)
                st.update(n=len(off), save={}, put=None)
                row["base"][x] = R.margins([prompt(h, T[x], q)])[0]["m"]
                D[x], st["save"] = st["save"], None
            for t in TARGETS:
                for d in DONORS:
                    st["put"] = (ix, D[d])
                    row["swap"][f"{t}<-{d}"] = R.margins([prompt(h, T[t], q)])[0]["m"]
            st["put"] = None
            fh.write(json.dumps(row) + "\n")
            if c % 25 == 0:
                print(c, f"{time.time() - t0:.0f}s", flush=True)
rows = [json.loads(v) for v in f.read_text().splitlines()]
x, g = np.array([r["base"]["pending"] for r in rows]), np.array([r["q"] for r in rows])
pid, rng = np.array([r["i"] for r in rows]), np.random.default_rng(0)
P = np.unique(pid)
W = [np.ones(len(rows))] + [np.bincount(rng.choice(P, len(P)), minlength=pid.max() + 1)[pid].astype(float) for _ in range(1000)]
txt = [f"{len(rows)} cases. k [95% CI]. Swap = attention outputs of layers 0-{LAST} on the question's disease name only."]
for c, get in [(f"no swap {b}", lambda r, b=b: r["base"][b]) for b in rows[0]["base"]] + [(c, lambda r, c=c: r["swap"][c]) for c in rows[0]["swap"]]:
    k = [kfit(x, np.array([get(r) for r in rows]), g, w) for w in W]
    txt.append(f"  {c:28s}{k[0]:+.2f} [{np.nanpercentile(k[1:], 2.5):+.2f},{np.nanpercentile(k[1:], 97.5):+.2f}]")
print("\n".join(txt))
(Path(a.out) / "RELOC.txt").write_text("\n".join(txt) + "\n")
