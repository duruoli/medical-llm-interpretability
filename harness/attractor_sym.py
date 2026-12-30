"""Experiment A (PLAN_attractor §3.1.1): is the downstream compensation symmetric around the NATURAL state?

The dose series of attractor_followup moves the patched units between 'patient mean' (a = 0) and 'no-result
deviation' (a = 1); the natural state is not on that axis. Here the axis goes through it:

  unit(beta) = natural value + beta * (no-result deviation - natural deviation)      (deviation = minus cell mean)

  beta = 0   the natural run (sanity check: margins equal the unpatched run)
  beta = 1   identical to the plain add-back (cond_<name>.json of the follow-up; not rerun)
  beta < 0   pushed the other way: the patient difference these units carry is erased MORE than naturally

Symmetric counterweight (generic Hydra): the later blocks respond along one straight line for beta < 0 and beta > 0.
Endpoint defence: they resist add-back (beta > 0) but not extra erasure (beta < 0).

Reuses the follow-up's saved pass (A.npz: no-result inputs per patient; A.json: cells; conds.json: unit sets).
Phase 1: one natural pass per patient and cell (inputs of the patched units -> natural deviation), saved.
Phase 2: for beta in --betas, for cond in --conds: cond_sym<beta>_<cond>.json (resumable: finished files skipped).

  python -u -m harness.attractor_sym --model Qwen/Qwen3.5-9B --fu /projects/p53430/medllm/attractor_gen/qwen35/fu \
      --selection /projects/p53430/medllm/attractor_gen/qwen35/probe/selection.json \
      --out /projects/p53430/medllm/attractor_gen/qwen35/sym --conds fixed_top_N,top_gN --betas -1,-0.5,0.5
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fu", required=True, help="attractor_followup output dir (A.npz, A.json, conds.json)")
    ap.add_argument("--selection", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conds", required=True)
    ap.add_argument("--betas", default="-1,-0.5,0.5")
    ap.add_argument("--domain", default="general", choices=list(DOMAINS))
    ap.add_argument("--limit", type=int, default=0, help="patients per test (smoke test only)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    set_domain(args.domain)
    fu, out = Path(args.fu), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((fu / "A.json").read_text())
    cells = [tuple(c) for c in meta["cells"]]
    names = [c for c in args.conds.split(",") if c]
    if (fu / "conds.json").exists():
        allconds = json.loads((fu / "conds.json").read_text())["conds"]
        conds = {n: allconds[n] for n in names}
    else:                                        # older follow-up runs (abdominal v3): the unit set is in each cond file
        conds = {n: json.loads((fu / f"cond_{n}.json").read_text())["spec"] for n in names}
    betas = [float(b) for b in args.betas.split(",") if b]
    comps = sorted({c for sp in conds.values() for c in sp}, key=lambda c: (int(c[1:]), c[0]))
    sel = json.loads(Path(args.selection).read_text())
    if args.limit:
        sel = {t: v[:args.limit] for t, v in sel.items()}
    items = build_items(DOMAINS[args.domain]["pool"], 0, "orig", args.domain)
    by_id = {it["hadm_id"]: it for it in items}
    A = np.load(fu / "A.npz")

    R = Runner(args.model, args.device, 1)
    U = Units(R, comps)
    M = Monitor(R, U)
    assert M.names == meta["names"], "block names differ from the follow-up run"
    tok = lambda s: R.tok(R.chat(s), add_special_tokens=False).input_ids
    ckey = lambda cell: "|".join(cell)

    # ---------------- phase 1: natural pass (inputs of every patched component at the answer position)
    npath = out / "nat.npz"
    if not npath.exists():
        t0 = time.time()
        save, res = {}, {}
        for i, (t, w, s) in enumerate(cells):
            ms, mons, X = [], [], {c: [] for c in comps}
            for hid in sel[t]:
                m, _, xin = U.run(tok(by_id[hid]["tests"][t]["pairs"][w][s]))
                ms.append(m); mons.append(M.vec().tolist())
                for c in comps:
                    X[c].append(xin[c].cpu().numpy().astype(np.float32))
            for c in comps:
                save[f"xS|{c}|{i}"] = np.stack(X[c])
            res[ckey((t, w, s))] = {"m": ms, "mon": mons}
            dm = np.abs(np.array(ms) - A[f"mS|{i}"][:len(ms)]).max() if f"mS|{i}" in A.files else float("nan")
            print(f"nat cell {i} {t}|{w}|{s}: {len(ms)} patients, max |m - saved unpatched m| {dm:.4f}", flush=True)
        np.savez(str(npath) + ".tmp.npz", **save)
        Path(str(npath) + ".tmp.npz").replace(npath)
        (out / "nat.json").write_text(json.dumps({"results": res}))
        print(f"phase 1: {(time.time() - t0) / 60:.1f} min", flush=True)
    N = np.load(npath)

    # ---------------- phase 2: patched runs along the axis through the natural state
    for b in betas:
        for name, spec in conds.items():
            pth = out / f"cond_sym{b:g}_{name}.json"
            if pth.exists():
                continue
            t0 = time.time()
            res = {}
            for i, (t, w, s) in enumerate(cells):
                idx = {c: torch.arange(U.mods[c].in_features) if u == "all" else U.expand(c, u) for c, u in spec.items()}
                val = {}
                for c in spec:
                    XS = torch.as_tensor(N[f"xS|{c}|{i}"]).float()
                    XB = torch.as_tensor(A[f"xB|{c}|{t}"][:len(XS)]).float()
                    val[c] = XS + b * ((XB - XB.mean(0)) - (XS - XS.mean(0)))
                ms, mons = [], []
                for k, hid in enumerate(sel[t]):
                    U.patch = {c: (idx[c].to(R.device), val[c][k][idx[c]].to(R.device)) for c in spec}
                    ms.append(U.run(tok(by_id[hid]["tests"][t]["pairs"][w][s]))[0])
                    mons.append(M.vec().tolist())
                U.patch = {}
                res[ckey((t, w, s))] = {"m": ms, "mon": mons}
            tmp = pth.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"spec": spec, "beta": b, "results": res}))
            tmp.replace(pth)
            print(f"sym beta {b:g} {name}: {(time.time() - t0) / 60:.1f} min", flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
