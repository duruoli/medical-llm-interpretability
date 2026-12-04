"""Does Qwen3.5-9B treat "X is unlikely" as new evidence (add to the start) or as a conclusion (replace the start)?
(PLAN_attractor §3.6.6; replaces the 'fixed accuracy' part of bayes_test, whose text switched the result off.)

The same verdict from three sources. Evidence independent of the history should be ADDED to the start (k near 1); a conclusion
by someone who knew the history may REPLACE it (k near 0).
  images  read from the images alone, without knowing the history
  all     read together with the full patient history
  weak    a screening test that is often wrong                     (should move little and keep k near 1)
S0 = the same line with "result pending" in place of the verdict.

Written before the run
  valid only if   likely minus unlikely > 1.5 for images and all, and SD(S0) is at least half of the usual 1.13
  told apart      k(images) clearly above k(all), and k(weak) highest
  not told apart  k(images) = k(all): the verdict replaces the start whatever its source

  python -m harness.source_test --out <dir> [--limit 4] [--analyse-only]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from harness.bayes_test import boot, ci, slope
from harness.scope_test import ASK, HI, LO, PENDING, history, prompt

SRC = {"plain": "CT abdomen/pelvis impression: ",
       "images": "CT abdomen/pelvis impression, read from the images alone without knowing the patient history: ",
       "all": "CT abdomen/pelvis impression, read together with the full patient history: ",
       "weak": "Screening test that is often wrong, impression: "}


def texts(h, q):
    P = {"pending": prompt(h, PENDING, q)}
    for s, t in SRC.items():
        P[f"{s}_0"] = prompt(h, t + "result pending.", q)
        P[f"{s}_no"] = prompt(h, t + f"{ASK[q].capitalize()} is unlikely.", q)
        P[f"{s}_yes"] = prompt(h, t + f"{ASK[q].capitalize()} is likely.", q)
    return P


def analyse(out):
    V = [json.loads(x) for x in (out / "rows.jsonl").read_text().splitlines()]
    G = lambda n: np.array([r["m"][n] for r in V])
    g, cl = np.array([r["q"] for r in V]), np.array([r["i"] for r in V])
    W, U0 = boot(cl), G("pending")
    mid = (U0 > LO) & (U0 < HI)                     # same patients for every source
    L = [f"{len(V)} patient-diseases, {mid.sum()} mid-prior on the usual start (the same ones in every row)",
         f"{'source':8s}{'mean S0':>9s}{'SD S0':>7s}{'yes-no':>8s} |{'k unlikely':>22s}{'move':>7s} |{'k likely':>22s}{'move':>7s} | k on the usual start: unlikely, likely"]
    for s in SRC:
        x, n, y = G(f"{s}_0"), G(f"{s}_no"), G(f"{s}_yes")
        L.append(f"{s:8s}{x[mid].mean():+9.2f}{x[mid].std():7.2f}{(y - n)[mid].mean():+8.2f} |{ci(lambda w: slope(x, n, g, w * mid), W):>22s}"
                 f"{(n - x)[mid].mean():+7.2f} |{ci(lambda w: slope(x, y, g, w * mid), W):>22s}{(y - x)[mid].mean():+7.2f} | "
                 f"{ci(lambda w: slope(U0, n, g, w * mid), W)}, {ci(lambda w: slope(U0, y, g, w * mid), W)}")
    L.append("difference images - all, k on the usual start: unlikely " +
             ci(lambda w: slope(U0, G("images_no") - G("all_no"), g, w * mid), W) + ", likely " +
             ci(lambda w: slope(U0, G("images_yes") - G("all_yes"), g, w * mid), W))
    print("\n".join(L))
    (out / "REPORT.txt").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--out", default="results/attractor/source_qwen35")
    ap.add_argument("--pool", default="data/sigmoid_pool.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="patients (smoke test)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.analyse_only:
        from harness.diagnose import Runner, build_items
        items = build_items(a.pool, a.limit)
        R = Runner(a.model, a.device, 1)
        C, t0 = [(q, i) for i in range(len(items)) for q in ASK], time.time()
        path = out / "rows.jsonl"
        done = len(path.read_text().splitlines()) if path.exists() else 0
        with path.open("a") as f:
            for j, (q, i) in enumerate(C[done:], 1):
                h = history(items[i]["tests"]["ct_appendix"]["B"])
                f.write(json.dumps(dict(q=q, i=i, m={n: R.margins([t])[0]["m"] for n, t in texts(h, q).items()})) + "\n")
                f.flush()
                if j in (5, 50) or j % 200 == 0:
                    s = time.time() - t0
                    print(f"{j}/{len(C) - done}  {s:.0f}s  (total about {s / j * (len(C) - done) / 60:.0f} min)", flush=True)
    analyse(out)


if __name__ == "__main__":
    main()
