"""Start check for the general yes/no pool (PLAN_attractor.md §3.4): does the "pending" line distort the start B?

In the first general run (diagnose --domain general) the start B looked too low and only weakly tied to the
background: P(Yes) about 0.25-0.38 when the background says "about 50 in 100", and against-evidence RAISED belief in
29% (Llama) / 51% (Qwen) of cases. Suspect: the placeholder line "More information is expected soon, but it has not
arrived yet." itself pushes toward No. The evidence prompts (F) do not contain it, so a biased B corrupts both the
push and the pull.

This re-measures B only, with several placeholder versions, and re-uses the F values of the earlier run:
  pending    the original line (control)
  none       "No further information is available."
  nonew      "There is no new information."
  nothing    "Nothing else has been reported."
  omit       the whole "New information:" block removed
For each version: calibration against the stated rate, AUC against the true answer, then pull, move and the share of
wrong-way moves per side. Last, an instrumental check: the slope of F on one version's B, instrumented by another
version's B, which removes noise specific to one placeholder prompt (the analogue of the sibling-test check).

  python -m harness.general_start_check --model meta-llama/Llama-3.1-8B-Instruct \
      --margins /projects/p53430/medllm/diagnose_general/Llama-3.1-8B-Instruct/margins.jsonl --out <dir>
  python -m harness.general_start_check --analyse-only --margins ... --out <dir>     # CPU, re-print
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from harness.gen_general import PENDING

VARIANTS = {"pending": PENDING, "none": "No further information is available.",
            "nonew": "There is no new information.", "nothing": "Nothing else has been reported.", "omit": None}
LO, HI = math.log(.02 / .98), math.log(.95 / .05)


def variant_text(b_prompt, line):
    block = f"\n\nNew information:\n{PENDING}"
    assert block in b_prompt, "B prompt does not hold the standard placeholder block"
    return b_prompt.replace(block, "" if line is None else f"\n\nNew information:\n{line}")


def measure(model_name, pool, out):
    from harness.core import Model
    M = Model(model_name)
    rows = []
    for k, it in enumerate(pool):
        b = it["tests"]["source"]["B"]          # all tests share one B prompt
        rows.append({"hadm_id": it["hadm_id"],
                     "B": {v: M.yesno(M.ids(variant_text(b, line)))["m"] for v, line in VARIANTS.items()}})
        if k % 40 == 0:
            print(f"{k}/{len(pool)}", flush=True)
    (out / "start_variants.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def auc(s, y):
    s, y = np.asarray(s), np.asarray(y, bool)
    p, n = s[y], s[~y]
    return float(((p[:, None] > n[None]) + 0.5 * (p[:, None] == n[None])).mean())


def slope(x, y):
    return np.cov(x, y, bias=True)[0, 1] / x.var()


def analyse(pool, margins, rows, out):
    info = {it["hadm_id"]: it for it in pool}
    Fby = {r["hadm_id"]: r["tests"] for r in margins}
    ids = [r["hadm_id"] for r in rows]
    truth = np.array([info[i]["true_disease"] == "yes" for i in ids])
    kind = np.array([info[i]["background"]["kind"] for i in ids])
    rate = np.array([info[i]["background"].get("rate", np.nan) for i in ids], float)
    tests = Fby[ids[0]]
    cells = [(t, w) for t in tests for w in tests[t] if isinstance(tests[t][w], dict)]
    F = {(t, w, s): np.array([Fby[i][t][w][s] for i in ids]) for t, w in cells for s in "PN"}
    Bv = {v: np.array([r["B"][v] for r in rows]) for v in VARIANTS}
    L = []
    rm = kind == "rate"
    lr = np.log(rate[rm] / (100 - rate[rm]))
    L.append(f"{'version':8s} meanP  B@50%   calib  AUC  | P: pull  move  wrong | N: pull  move  wrong | n mid")
    for v, B in Bv.items():
        mid = (B > LO) & (B < HI)
        b50 = np.median(B[rm][rate[rm] == 50])
        row = f"{v:8s} {np.mean(1 / (1 + np.exp(-B))):.2f}  {1 / (1 + math.exp(-b50)):.2f}   {slope(lr, B[rm]):.2f}   {auc(B, truth):.2f} |"
        for s in "PN":
            ps = [1 - slope(B[mid], F[(t, w, s)][mid]) for t, w in cells]
            mv = [np.mean(F[(t, w, s)][mid] - B[mid]) for t, w in cells]
            wr = [np.mean((F[(t, w, s)][mid] - B[mid]) * (1 if s == "N" else -1) > 0) for t, w in cells]
            row += f"    {np.median(ps):+.2f}  {np.median(mv):+.2f}  {np.median(wr):.2f} |"
        L.append(row + f" {mid.sum()}")
    L.append("meanP = mean P(Yes) of the start; B@50% = median start P(Yes) when the background states 50 in 100;")
    L.append("calib = slope of B on the logit of the stated rate (1 = follows the stated rate); wrong = share of mid cases")
    L.append("moved against the evidence. pull/move/wrong: median over the 12 cells of each side.")
    L.append("")
    L.append("Instrumented pull (slope of F on B_x, instrument B_z; removes noise specific to one placeholder prompt):")
    for x, z in (("omit", "none"), ("none", "omit"), ("pending", "omit"), ("nonew", "nothing")):
        mid = (Bv[x] > LO) & (Bv[x] < HI)
        s_line = f"  B={x:8s} instr={z:8s}"
        for s in "PN":
            ols = [1 - slope(Bv[x][mid], F[(t, w, s)][mid]) for t, w in cells]
            iv = [1 - np.cov(F[(t, w, s)][mid], Bv[z][mid])[0, 1] / np.cov(Bv[x][mid], Bv[z][mid])[0, 1] for t, w in cells]
            s_line += f"   {s}: pull {np.median(ols):+.2f} -> instrumented {np.median(iv):+.2f}"
        L.append(s_line + f"   corr(B_x, B_z) {np.corrcoef(Bv[x][mid], Bv[z][mid])[0, 1]:.2f}")
    text = "\n".join(L)
    (out / "start_check.txt").write_text(text + "\n")
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--pool", default="data/general_pool.jsonl")
    ap.add_argument("--margins", required=True, help="margins.jsonl of diagnose --domain general (gives F)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pool = [json.loads(l) for l in open(a.pool)]
    margins = [json.loads(l) for l in open(a.margins)]
    if a.analyse_only:
        rows = [json.loads(l) for l in open(out / "start_variants.jsonl")]
    else:
        rows = measure(a.model, pool, out)
    analyse(pool, margins, rows, out)


if __name__ == "__main__":
    main()
