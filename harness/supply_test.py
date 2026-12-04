"""Qwen3.5-9B: layers 14-16 decide how much of the start survives "X is likely" (0.59) / "X is unlikely" (0.11). Is the start
not delivered under "unlikely", or delivered but blocked by the verdict? (PLAN_attractor §3.6.5)

The attention outputs on the tail (all tokens after the word likely/unlikely, identical in both lines) are split, per disease:
  output of a patient = VERDICT part (mean over the patients, same line) + PATIENT part (this patient minus that mean)
and put back as any combination, into either prompt:
  verdict  yes | no
  patient  yes | no | zero (everybody gets the mean) | other (patient part of ANOTHER patient, from the "likely" line)

Written before the run (window 14-16; k in the "unlikely" prompt, 0.11 without a swap, about 0.56 with verdict yes + patient yes)
  not delivered   verdict no + patient yes -> k clearly up ; verdict yes + patient no -> stays low
  blocked         verdict no + patient yes -> stays low    ; verdict yes + patient no -> k up
  both            only the two together raise it
Same split in the "likely" prompt (0.59): what removes the start there?
  supplied        verdict yes + patient zero -> k falls as far as with patient no : "likely" adds the start, "unlikely" adds nothing
  removed         verdict yes + patient zero -> k stays up, only patient no lowers it : "unlikely" takes the start away
"other" checks that the patient part carries the start: the answer must follow the other patient's start.
A limit: patient part = everything that differs between patients, not only the start.

  python -m harness.supply_test --margins margins.json --out out [--shard 0/2] [--per 3]
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from harness.origin_test import line_text, pick
from harness.scope_test import ASK, history, prompt

WIN = {"14-16": (14, 16), "11-13": (11, 13), "14-18": (14, 18)}
LINE = {"yes": "own_yes", "no": "own_no"}
PAT = ("yes", "no", "zero", "other")
NBOOT = 500


def run(a, items, out):
    import torch
    from harness.diagnose import Runner
    R = Runner(a.model, a.device, 1)
    obs = pick(json.loads(Path(a.margins).read_text()), a.per)
    lo, hi = min(w[0] for w in WIN.values()), max(w[1] for w in WIN.values())
    st = {"n": 0, "save": None, "put": None}             # put: {layer: tensor for the tail}

    def hook(L):
        def f(m, args, o):
            h = o[0] if isinstance(o, tuple) else o
            if st["save"] is not None:
                st["save"][L] = h[0, -st["n"]:].float().clone()
            if not st["put"] or L not in st["put"]:
                return None
            h = h.clone()
            h[0, -st["n"]:] = st["put"][L].to(h.dtype)
            return (h, *o[1:]) if isinstance(o, tuple) else h
        return f
    hooked = set()
    for name, m in R.hf.named_modules():
        g = re.fullmatch(r".*\.layers\.(\d+)\.(self_attn|linear_attn)", name)
        if g and "visual" not in name and lo <= int(g[1]) <= hi:
            m.register_forward_hook(hook(int(g[1])))
            hooked.add(int(g[1]))
    assert hooked == set(range(lo, hi + 1)), f"hooked layers {sorted(hooked)}"

    def tail(text):
        full = R.chat(text)
        enc = R.tok(full, add_special_tokens=False, return_offsets_mapping=True)
        w = full.index("likely.", full.rindex("New test result:\n")) + len("likely")
        return [t for t, (u, _) in zip(enc.input_ids, enc.offset_mapping) if u >= w]

    def forward(text, save=False, put=None):
        st.update(save={} if save else None, put=put)
        m = R.margins([text])[0]["m"]
        s, st["save"], st["put"] = st["save"], None, None
        return m, s
    k, n = map(int, a.shard.split("/"))
    todo = list(ASK)[k::n]
    total, c, t0 = sum(q in todo for q, _ in obs), 0, time.time()
    with (out / f"supply_{k}of{n}.jsonl").open("w") as fh:
        for q in todo:
            pats, ids, T, D, base = [i for p, i in obs if p == q], None, {}, {}, {}
            for i in pats:
                h = history(items[i]["tests"]["ct_appendix"]["B"])
                T[i] = {x: prompt(h, line_text(q, x), q) for x in ("pending", *LINE.values())}
                for v, x in LINE.items():
                    t = tail(T[i][x])
                    ids = ids or t
                    assert t == ids, "the tokens after the verdict word differ between prompts"
                st["n"] = len(ids)
                base[i] = {"pending": forward(T[i]["pending"])[0]}
                for v, x in LINE.items():
                    base[i][v], D[i, v] = forward(T[i][x], save=True)
            mean = {v: {L: torch.stack([D[i, v][L] for i in pats]).mean(0) for L in hooked} for v in LINE}
            perm = np.random.default_rng(0).permutation(len(pats))
            src = {pats[perm[j]]: pats[perm[(j + 1) % len(pats)]] for j in range(len(pats))}      # one cycle: never the patient itself
            for i in pats:
                row = {"q": q, "i": i, "src": src[i], "base": base[i], "swap": {}}
                for w, (u0, u1) in WIN.items():
                    for v in LINE:
                        for p in PAT:
                            put = {}
                            for L in range(u0, u1 + 1):
                                part = (0 if p == "zero" else D[src[i], "yes"][L] - mean["yes"][L] if p == "other"
                                        else D[i, p][L] - mean[p][L])
                                put[L] = mean[v][L] + part
                            for t, x in LINE.items():
                                row["swap"][f"{t}|{w}|{v}|{p}"] = forward(T[i][x], put=put)[0]
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                c += 1
                if c in (1, 3) or c % 10 == 0:
                    s = time.time() - t0
                    print(f"{c}/{total}  {s:.0f}s  (total about {s / c * total / 60:.0f} min)", flush=True)


def analyse(out):
    rows = [json.loads(v) for f in sorted(out.glob("supply_*.jsonl")) for v in f.read_text().splitlines()]
    S0 = {(r["q"], r["i"]): r["base"]["pending"] for r in rows}
    g, pid = np.array([r["q"] for r in rows]), np.array([r["i"] for r in rows])
    own, so = np.array([S0[r["q"], r["i"]] for r in rows]), np.array([S0[r["q"], r["src"]] for r in rows])
    rng, P = np.random.default_rng(0), np.unique(pid)
    W = [np.ones(len(rows))] + [np.bincount(rng.choice(P, len(P)), minlength=pid.max() + 1)[pid].astype(float) for _ in range(NBOOT)]

    def fit(y, w, two=False):
        A, z = np.stack([own, so] if two else [own], 1).astype(float), np.array(y, float)
        for q in np.unique(g):
            m = g == q
            if w[m].sum():
                A[m] -= np.average(A[m], axis=0, weights=w[m])
                z[m] -= np.average(z[m], weights=w[m])
        return np.linalg.lstsq(A.T @ (A * w[:, None]), A.T @ (z * w), rcond=None)[0]

    txt = []

    def say(s=""):
        txt.append(s)
        print(s)

    def cell(y, two=False):
        B = np.array([fit(y, w, two)[-1] for w in W])
        return f"{B[0]:+.2f} [{np.percentile(B[1:], 2.5):+.2f},{np.percentile(B[1:], 97.5):+.2f}]"
    say(f"{len(rows)} cases. k = share of the start kept [95% CI, patients resampled]; (move) = mean answer - mean S0.")
    for x in ("pending", *LINE):
        y = np.array([r["base"][x] for r in rows])
        say(f"  no swap {x:8s} {cell(y)}  ({(y - own).mean():+.1f})")
    say("\nCheck: own verdict + own patient part must change nothing. Largest difference in logits:")
    for t in LINE:
        say(f"  {t:4s} {max(abs(r['swap'][f'{t}|{w}|{t}|{t}'] - r['base'][t]) for r in rows for w in WIN):.3f}")
    for w in WIN:
        say(f"\nLayers {w}. verdict part + patient part      into the 'unlikely' prompt      into the 'likely' prompt")
        for v in LINE:
            for p in PAT:
                c = []
                for t in ("no", "yes"):
                    y = np.array([r["swap"][f"{t}|{w}|{v}|{p}"] for r in rows])
                    c.append(f"{cell(y)} ({(y - own).mean():+.1f})")
                    if p == "other":
                        c[-1] += f" source {cell(y, True)}"
                say(f"  verdict {v:4s} patient {p:6s}" + "".join(f"   {s:>34s}" for s in c))
    (out / "REPORT.txt").write_text("\n".join(txt) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--margins", default="results/attractor/scope_qwen35/margins.json")
    ap.add_argument("--out", default="results/attractor/supply_qwen35")
    ap.add_argument("--pool", default="data/sigmoid_pool.jsonl")
    ap.add_argument("--per", type=int, default=25, help="patients per asked disease")
    ap.add_argument("--shard", default="0/1", help="k/n: this process does every n-th disease from k")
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
