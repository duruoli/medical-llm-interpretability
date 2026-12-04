"""Bootstrap-over-patients 95% CIs for the positive/negative imbalance (from harness/margins_dump.py output).

Per test: exp(mean over wordings of asym), signed (>1 = positives over-weighted), as in the DDW abstract / Fig. 1.
Overall: exp(mean over all cells of |asym|), the harness score (0.91 -> 0.30 in the paper = 2.5x -> 1.35x).
The mid-prior case set is fixed once from the original model (as in final_eval); a bootstrap replicate
resamples the 94 patients with replacement and keeps each test's mid cases with their multiplicity.
Paired: the same resampled patients are used for every arm, so edit-vs-random differences get a CI too.

  python -m harness.bootstrap_ci results/bootstrap/margins_C3.json --n 2000
"""
import argparse
import json
import math

import numpy as np

from harness.config import DOWN_FLOOR, lit_moves


def cell_asyms(m, tests, mid, idx_count):
    """asym per (test, wording) cell, using patients weighted by their bootstrap multiplicity."""
    out = {}
    for test, pairs in tests.items():
        lu, ld = lit_moves(test)
        ids = [i for i in mid[test] for _ in range(idx_count[i])]
        if not ids:
            continue
        b = np.array([m[i][test]["B"] for i in ids])
        for pair in pairs:
            up = (np.array([m[i][test][pair]["P"] for i in ids]) - b).mean()
            dn = (b - np.array([m[i][test][pair]["N"] for i in ids])).mean()
            out[(test, pair)] = math.log(max(up, DOWN_FLOOR) / max(dn, DOWN_FLOOR)) - math.log(lu / ld)
    return out


def summarize(asyms, tests):
    per_test = {t: math.exp(np.mean([a for (tt, _), a in asyms.items() if tt == t])) for t in tests}
    overall = math.exp(np.mean([abs(a) for a in asyms.values()]))
    per_test_abs = {t: math.exp(np.mean([abs(a) for (tt, _), a in asyms.items() if tt == t])) for t in tests}
    return per_test, per_test_abs, overall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("margins")
    ap.add_argument("--extra", nargs="*", default=[], help="more margins files; only their random_* arms are used")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="write the summary JSON here")
    args = ap.parse_args()
    d = json.load(open(args.margins))
    tests, mid, arms = d["tests"], {k: v for k, v in d["mid"].items()}, d["arms"]
    for f in args.extra:
        e = json.load(open(f))
        assert e["mid"] == d["mid"] and e["n_patients"] == d["n_patients"], f"{f}: different patients/mid set"
        arms.update({a: m for a, m in e["arms"].items() if a.startswith("random")})
    n = d["n_patients"]
    rng = np.random.default_rng(args.seed)

    ones = [1] * n
    point = {a: summarize(cell_asyms(m, tests, mid, ones), tests) for a, m in arms.items()}
    boots = {a: {"per_test": {t: [] for t in tests}, "per_test_abs": {t: [] for t in tests}, "overall": []}
             for a in arms}
    for _ in range(args.n):
        cnt = np.bincount(rng.integers(0, n, n), minlength=n).tolist()
        for a, m in arms.items():
            pt, pta, ov = summarize(cell_asyms(m, tests, mid, cnt), tests)
            for t in tests:
                boots[a]["per_test"][t].append(pt[t])
                boots[a]["per_test_abs"][t].append(pta[t])
            boots[a]["overall"].append(ov)

    ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    res = {"n_boot": args.n, "n_patients": n, "mid_n": {t: len(v) for t, v in mid.items()}, "arms": {}}
    for a in arms:
        pt, pta, ov = point[a]
        res["arms"][a] = {
            "overall": [ov, *ci(boots[a]["overall"])],
            "per_test_signed": {t: [pt[t], *ci(boots[a]["per_test"][t])] for t in tests},
            "per_test_abs": {t: [pta[t], *ci(boots[a]["per_test_abs"][t])] for t in tests},
        }
    # paired differences on the log scale (overall score = mean |asym|)
    lo = {a: np.log(boots[a]["overall"]) for a in arms}
    rand = [a for a in arms if a.startswith("random")]
    res["paired"] = {}
    for a in ["original", *rand]:
        diff = lo[a] - lo["edit"]
        res["paired"][f"{a} - edit (mean|asym|)"] = {
            "point": math.log(point[a][2]) - math.log(point["edit"][2]), "ci": ci(diff),
            "frac_boot_edit_not_better": float(np.mean(diff <= 0))}

    # randomization test: is the edit's score below every random edit of the same support and size?
    r_scores = sorted(point[a][2] for a in rand)
    k = sum(s <= point["edit"][2] for s in r_scores)
    res["randomization"] = {"n_random": len(rand), "edit": point["edit"][2], "random_min": r_scores[0],
                            "random_max": r_scores[-1], "n_random_at_or_below_edit": k,
                            "p_one_sided": (k + 1) / (len(rand) + 1)}

    print(f"{n} patients, {args.n} bootstrap replicates; mid cases per test {res['mid_n']}")
    z = res["randomization"]
    print(f"randomization test: edit {z['edit']:.2f}x vs {z['n_random']} random edits "
          f"({z['random_min']:.2f}-{z['random_max']:.2f}x); {k} at or below edit; p = {z['p_one_sided']:.3f}")
    for a, r in res["arms"].items():
        o = r["overall"]
        print(f"\n[{a}] overall imbalance {o[0]:.2f}x (95% CI {o[1]:.2f}-{o[2]:.2f})")
        for t in tests:
            s, b = r["per_test_signed"][t], r["per_test_abs"][t]
            print(f"   {t:18s} signed {s[0]:.2f}x ({s[1]:.2f}-{s[2]:.2f})   |.| {b[0]:.2f}x ({b[1]:.2f}-{b[2]:.2f})")
    print()
    for k, v in res["paired"].items():
        print(f"{k}: log-ratio {v['point']:.3f} (95% CI {v['ci'][0]:.3f} to {v['ci'][1]:.3f}); "
              f"fraction of replicates where edit not better: {v['frac_boot_edit_not_better']:.4f}")
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
