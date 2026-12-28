"""Check 2 for the late damping (PLAN_attractor §3.1.2): does the answer position still carry the start S0 in
directions OTHER than the answer readout, so that the late layers have something to give back?

This script only dumps residuals (GPU, one forward per prompt, no patching); the probes run offline in
results/attractor/scripts/s0_probe.py.

For every patient of the follow-up's selection: the residual stream at the answer position (last token) after every
decoder layer, on
  - the no-result prompt (B: S0 is its own margin)            -> resB|<test>  (n, L, d) float16
  - every result prompt of the follow-up's cells (natural run) -> resS|<cell> (n, L, d) float16
plus margins (mB|<test>, mS|<cell>) and the answer readout wg = (W_U[Yes] - W_U[No]) * final-norm gain.
Saved one file per test / cell under --out (resumable: finished files are skipped).

  python -u -m harness.resid_dump --model Qwen/Qwen3.5-9B --fu /projects/p53430/medllm/attractor_gen/qwen35/fu \
      --selection /projects/p53430/medllm/attractor_gen/qwen35/probe/selection.json \
      --out /projects/p53430/medllm/attractor_gen/qwen35/resid
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from harness.attractor_units import Units
from harness.diagnose import DOMAINS, Runner, build_items, set_domain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fu", required=True, help="attractor_followup output dir (A.json: cells)")
    ap.add_argument("--selection", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--domain", default="general", choices=list(DOMAINS))
    ap.add_argument("--limit", type=int, default=0, help="patients per test (smoke test only)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    set_domain(args.domain)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((Path(args.fu) / "A.json").read_text())
    cells = [tuple(c) for c in meta["cells"]]
    sel = json.loads(Path(args.selection).read_text())
    if args.limit:
        sel = {t: v[:args.limit] for t, v in sel.items()}
    items = build_items(DOMAINS[args.domain]["pool"], 0, "orig", args.domain)
    by_id = {it["hadm_id"]: it for it in items}
    tests = sorted({t for t, _, _ in cells})

    R = Runner(args.model, args.device, 1)
    U = Units(R, [])                                     # wg, final-norm capture, margin
    nL = R.cfg.num_hidden_layers
    cap = {}
    for L in range(nL):
        layer = R.hf.get_submodule(f"{U.prefix}.{L}")
        layer.register_forward_hook(
            lambda m, a, o, L=L: cap.__setitem__(L, (o[0] if isinstance(o, tuple) else o)[0, -1].detach().float().cpu()))
    tok = lambda s: R.tok(R.chat(s), add_special_tokens=False).input_ids
    np.save(out / "wg.npy", U.wg.float().cpu().numpy())
    (out / "meta.json").write_text(json.dumps({"model": args.model, "cells": cells, "tests": tests, "n_layers": nL,
                                               "selection": args.selection, "limit": args.limit}))

    def run(text):
        m = U.run(tok(text))[0]
        return m, torch.stack([cap[L] for L in range(nL)]).numpy().astype(np.float16)

    t0 = time.time()
    bcache = {}                                          # general pool: one no-result prompt shared by every test
    for t in tests:
        p = out / f"B_{t}.npz"
        if p.exists():
            continue
        for h in sel[t]:
            txt = by_id[h]["tests"][t]["B"]
            if txt not in bcache:
                bcache[txt] = run(txt)
        ms, rs = zip(*[bcache[by_id[h]["tests"][t]["B"]] for h in sel[t]])
        np.savez(p, m=np.array(ms), res=np.stack(rs))
        print(f"B {t}: {len(ms)} patients, {(time.time() - t0) / 60:.1f} min", flush=True)
    for i, (t, w, s) in enumerate(cells):
        p = out / f"S_{i}.npz"
        if p.exists():
            continue
        ms, rs = zip(*[run(by_id[h]["tests"][t]["pairs"][w][s]) for h in sel[t]])
        np.savez(p, m=np.array(ms), res=np.stack(rs))
        print(f"S cell {i} {t}|{w}|{s}: {(time.time() - t0) / 60:.1f} min", flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
