"""The simplest belief update with a true positive / negative result and a known lnLR. (PLAN_attractor §3.6.6, Qwen3.5-9B)

"There are 100 boxes: 30 contain a coin and 70 are empty." The start is a number that only has to be read. A scanner that is right
90% of the time, coin or not, says positive or negative: lnLR = +2.2 or -2.2 for every box.
Asked both ways (contains a coin? / is empty?), so a negative RESULT is separated from a No ANSWER.
  posneg   "positive" / "negative"
  found    "a coin found" / "no coin found"
  verdict  "a coin is likely" / "a coin is unlikely"          (the medical wording)
  control  no result, but the number of boxes is already the correct Bayesian answer after the result:
           the k and the move that the answer scale itself allows

Written before the run
  usable      corr(S0, T) >= 0.8 and slope >= 0.2 (same rule as urn_test)
  Bayesian    k equals the control's k ; positive and negative move as far as their controls
  attractor   k clearly below the control's k
  imbalance   k or move differs between positive and negative by more than it does in the controls

  python -m harness.box_test --out <dir> [--analyse-only] [--dry-run]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from harness.bayes_test import boot, ci, slope
from harness.urn_test import load, usable

#        plural, with it, without it, asked: present, asked: absent, found, not found
STORY = {"box": ("boxes", "contain a coin", "are empty", "Does this box {}contain a coin?", "Is this box {}empty?", "a coin", "no coin"),
         "lamp": ("lamps", "are broken", "work", "Is this lamp {}broken?", "Does this lamp {}work?", "a fault", "no fault"),
         "egg": ("eggs", "are rotten", "are fresh", "Is this egg {}rotten?", "Is this egg {}fresh?", "rot", "no rot")}
QUEST = {"is": "", "probably": "probably "}
LR = math.log(9)


def cases():
    return [dict(fmt=q, s=s, x=x, p=p, T=math.log(p / (100 - p)) * (1 if x == "present" else -1))
            for q in QUEST for s in STORY for x in ("present", "absent") for p in range(5, 100, 5)]


def texts(c):
    pl, has, no, qp, qa, fo, nf = STORY[c["s"]]
    ask = (qp if c["x"] == "present" else qa).format(QUEST[c["fmt"]])

    def text(res, p=c["p"]):
        return (f"There are 100 {pl}: {p} {has} and {100 - p} {no}. One {c['s']} was picked at random and put in a scanner. The scanner "
                f"is right 90% of the time, both for {pl} that {has} and for {pl} that {no}.\n\nScanner result:\n{res}\n\n{ask}\n\n"
                "Answer Yes or No only.")

    def post(d):
        return min(99, max(1, round(100 / (1 + math.exp(-(math.log(c["p"] / (100 - c["p"])) + d * LR))))))
    cap = fo[0].upper() + fo[1:]
    return {"pending": text("Result pending."),
            "posneg_pos": text("Positive."), "posneg_neg": text("Negative."),
            "found_pos": text(f"{cap} found."), "found_neg": text(f"{nf[0].upper() + nf[1:]} found."),
            "verdict_pos": text(f"{cap} is likely."), "verdict_neg": text(f"{cap} is unlikely."),
            "control_pos": text("Result pending.", post(1)), "control_neg": text("Result pending.", post(-1))}


def analyse(out):
    rows, L = load(out, "rows.jsonl"), []
    for q in QUEST:
        for x in ("present", "absent"):
            V = [r for r in rows if r["fmt"] == q and r["x"] == x]
            G = lambda n: np.array([r["m"][n] for r in V])
            c, b = usable(V)
            g, T, S0 = np.array([r["s"] for r in V]), np.array([r["T"] for r in V]), G("pending")
            W = boot(np.arange(len(V)))
            L.append(f"\nQUESTION '{q}', asked whether it is {x.upper()}: {len(V)} cases, mean S0 {S0.mean():+.2f}, SD {S0.std():.2f}; start: corr {c:+.2f}, "
                     f"slope {b:+.2f} -> {'USABLE' if c >= .8 and b >= .2 else 'NOT usable'}; lowest P(Yes)+P(No) {min(r['mass'] for r in V):.2f}")
            L.append(f"  {'result':14s}{'k (on S0)':>22s}{'k_iv (on T)':>22s}{'move':>8s}{'SD(S1)/SD(S0)':>15s}")
            for n in list(V[0]["m"])[1:]:
                y = G(n)
                L.append(f"  {n:14s}{ci(lambda w: slope(S0, y, g, w), W):>22s}{ci(lambda w: slope(S0, y, g, w, T), W):>22s}"
                         f"{(y - S0).mean():+8.2f}{y.std() / S0.std():15.2f}")
    print("\n".join(L))
    (out / "REPORT.txt").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--out", default="results/attractor/box_qwen35")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    C = cases()
    if a.dry_run:
        print(len(C), "cases x", len(texts(C[0])), "prompts")
        for c in (C[5], C[-30]):
            for n, t in texts(c).items():
                print(f"--- {n}\n{t}" if n == "pending" else f"--- {n}: {t.split('result:')[1].split(chr(10))[1]}   [{t.split('.')[0]}]")
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.analyse_only:
        from harness.diagnose import Runner
        R = Runner(a.model, a.device, 1)
        done = len(load(out, "rows.jsonl"))
        with (out / "rows.jsonl").open("a") as f:
            for c in C[done:]:
                r = {n: R.margins([t])[0] for n, t in texts(c).items()}
                f.write(json.dumps(c | {"m": {n: v["m"] for n, v in r.items()}, "mass": min(v["mass"] for v in r.values())}) + "\n")
                f.flush()
    analyse(out)


if __name__ == "__main__":
    main()
