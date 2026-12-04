"""Dump per-patient Yes-No margins on a suite's TEST split for: the original model, one edit, and
N random controls (same support/norm, different seeds). Numbers only (no prompt text, no hadm_id),
so the output can be copied back for bootstrap CIs (harness/bootstrap_ci.py).

  python -m harness.margins_dump --suite repair \
      --edit /projects/p53430/medllm/harness_r6/work/C3_L28k8_A1x075.pt \
      --seeds 0 1 2 --out /projects/p53430/medllm/bootstrap/margins_C3.json
"""
import argparse
import json
import time
from pathlib import Path

from harness.config import SUITES
from harness.core import Model, load_edit, load_items, mid_cases, random_control, run_items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--suite", default="repair", choices=list(SUITES))
    ap.add_argument("--edit", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    suite = SUITES[args.suite]

    model = Model(args.model, args.device)
    items = load_items(suite["test"])
    deltas = load_edit(args.edit)
    t0 = time.time()

    arms = {"original": run_items(model, items)}
    print(f"original ({time.time() - t0:.0f}s)", flush=True)
    stats = model.apply(deltas, 1.0)
    arms["edit"] = run_items(model, items)
    model.reset()
    print(f"edit nnz {stats['nnz']:,} ({time.time() - t0:.0f}s)", flush=True)
    for s in args.seeds:
        model.apply(random_control(deltas, seed=s), 1.0)
        arms[f"random_seed{s}"] = run_items(model, items)
        model.reset()
        print(f"random seed {s} ({time.time() - t0:.0f}s)", flush=True)

    out = {
        "model": args.model, "suite": args.suite, "edit": Path(args.edit).name, "n_patients": len(items),
        "tests": {t: list(v["pairs"]) for t, v in items[0]["tests"].items()},
        "heldout_tests": sorted(suite["heldout_tests"]),
        "heldout_wordings": {t: sorted(v) for t, v in suite["heldout_wordings"].items()},
        "mid": mid_cases(arms["original"], items),
        "arms": arms,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out))
    print(f"-> {args.out}", flush=True)


if __name__ == "__main__":
    main()
