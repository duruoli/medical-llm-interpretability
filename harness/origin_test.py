"""Where does the rewriting of the start begin in Qwen3.5-9B, and do the different losses begin in the same place?
(PLAN_attractor §3.6, follow-up of scope_test.py)

Attention (full or linear) is the only way the result line can reach the question tokens. So the attention outputs on
all tokens from the question on ("suffix") are a complete cut: take them all from the donor prompt and the target prompt
must answer exactly like the donor (checked: condition "all"). Taking them from some layers only shows when the loss enters.

Swap = run the TARGET prompt, with the attention outputs on the suffix tokens taken from the DONOR prompt (same patient,
same question, other result line). k = slope of the answer on S0 over patients (1 = start kept, 0 = lost).

Pairs (target <- donor):
  match     other_no <- own_no    same kind of sentence, only the denied disease differs: what makes it "the asked one"?
  deny      pending  <- own_no    loss 1: the asked disease is denied         (k about 0.14)
  affirm    pending  <- own_yes   loss 2: the asked disease is affirmed       (k about 0.54)
  stone     pending  <- stone_yes loss 3: another diagnosis is affirmed       (k about 0.59)
  match_r   own_no   <- other_no  the reverse of match: from which layer on does the swap rescue the start?

Conditions:
  upto:L   layers 0..L from the donor   -> first L where k falls = the loss has already entered by L
  from:L   layers L..end from the donor -> last L where k is still low = nothing before L is needed
  one:L    a single layer
  seg:a-b:S layers a..b, only on one part of the suffix: pre (before the disease name), name, post (rest of the question
           and the instruction), tmpl (chat template tokens up to the answer)

  python -m harness.origin_test --margins <scope margins.json> --out <dir> [--shard 0/2] [--limit 2] [--analyse-only]
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from harness.scope_test import ASK, HI, LO, history, lines, prompt

PAIRS = {"match": ("other_no", "own_no"), "deny": ("pending", "own_no"), "affirm": ("pending", "own_yes"),
         "stone": ("pending", "stone_yes"), "match_r": ("own_no", "other_no")}
SEGS = ("pre", "name", "post", "tmpl")
NBOOT = 1000


def conditions(nl):
    C = {"all": (0, nl - 1, None)}
    C |= {f"upto:{L}": (0, L, None) for L in (3, 5, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 23)}
    C |= {f"from:{L}": (L, nl - 1, None) for L in (5, 9, 11, 13, 14, 15, 16, 17, 18, 19, 20, 24)}
    C |= {f"one:{L}": (L, L, None) for L in range(8, 20)}
    C |= {f"seg:{a}-{b}:{s}": (a, b, s) for a, b in ((0, 15), (16, 18), (0, 18)) for s in SEGS}
    return C


def other(q):
    """The other disease used for 'other_no': the next one in the list, so each is used once."""
    k = list(ASK)
    return k[(k.index(q) + 1) % len(k)]


def line_text(q, name):
    return lines(q)[f"other:{other(q)}_no" if name == "other_no" else name]


def pick(margins, per):
    """per patients per asked disease, evenly spread over the mid-prior starts."""
    obs = []
    for q in ASK:
        x = np.array(margins[f"cross|{q}|pending"], float)
        idx = np.where((x > LO) & (x < HI))[0]
        idx = idx[np.argsort(x[idx])]
        obs += [(q, int(i)) for i in idx[np.unique(np.linspace(0, len(idx) - 1, per).round().astype(int))]]
    return obs


# ---- GPU -------------------------------------------------------------------------------------------
def run(a, items, out):
    import torch
    from harness.diagnose import Runner
    R = Runner(a.model, a.device, 1)
    layers = {}
    for n, m in R.hf.named_modules():
        g = re.fullmatch(r".*\.layers\.(\d+)\.(self_attn|linear_attn)", n)
        if g and "visual" not in n:
            layers[int(g[1])] = m
    nl = len(layers)
    assert sorted(layers) == list(range(nl)), "missing attention modules"
    kinds = "".join("F" if m.__class__.__name__.endswith("Attention") else "l" for _, m in sorted(layers.items()))
    print(f"{nl} layers, F = full attention, l = linear: {kinds}", flush=True)
    st = {"mode": None}

    def hook(L):
        def f(m, args, o):
            if st["mode"] is None:
                return None
            h = o[0] if isinstance(o, tuple) else o
            if st["mode"] == "save":
                st["buf"][L] = h[0, -st["n"]:].clone()
                return None
            lo, hi, mask = st["cond"]
            if not lo <= L <= hi:
                return None
            h = h.clone()
            d = st["donor"][L]
            if mask is None:
                h[0, -st["n"]:] = d
            else:
                h[0, -st["n"]:][mask] = d[mask]
            return (h, *o[1:]) if isinstance(o, tuple) else h
        return f
    for L, m in layers.items():
        m.register_forward_hook(hook(L))

    def suffix(text, q):
        """ids of the tokens from the question on, and the part each belongs to."""
        full = R.chat(text)
        enc = R.tok(full, add_special_tokens=False, return_offsets_mapping=True)
        s = full.rindex("Does this patient have ")
        n0 = full.index(ASK[q], s)
        n1, e = n0 + len(ASK[q]), full.index("Answer Yes or No only.", s) + len("Answer Yes or No only.")
        ids, part = [], []
        for t, (u, v) in zip(enc.input_ids, enc.offset_mapping):
            if u >= s:
                ids.append(t)
                part.append("tmpl" if u >= e else "post" if u >= n1 else "name" if v > n0 else "pre")
        return ids, part

    C = conditions(nl)
    obs = pick(json.loads(Path(a.margins).read_text()), a.per)
    if a.limit:
        obs = obs[::max(1, len(obs) // a.limit)][:a.limit]
    k, n = map(int, a.shard.split("/"))
    obs = obs[k::n]
    path = out / f"swap_{k}of{n}.jsonl"
    done = {(r["q"], r["i"]) for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    print(f"{len(obs)} patient-questions ({len(done)} done), {len(PAIRS)} pairs x {len(C)} conditions", flush=True)
    t0, c = time.time(), 0
    for q, i in obs:
        if (q, i) in done:
            continue
        h = history(items[i]["tests"]["ct_appendix"]["B"])
        names = sorted({x for p in PAIRS.values() for x in p})
        T = {x: prompt(h, line_text(q, x), q) for x in names}
        sx = {x: suffix(t, q) for x, t in T.items()}
        ids, part = sx["pending"]
        assert all(v == (ids, part) for v in sx.values()), "the question tokens differ between prompts"
        if c == 0:
            print([(s, R.tok.decode([t for t, p in zip(ids, part) if p == s])) for s in SEGS], flush=True)
        masks = {s: torch.tensor([p == s for p in part], device=R.device) for s in SEGS} | {None: None}
        base, D = {}, {}
        for x in names:
            st.update(mode="save", n=len(ids), buf={})
            base[x] = R.margins([T[x]])[0]["m"]
            D[x] = st["buf"]
        row = {"q": q, "i": i, "base": base, "swap": {}}
        for p, (tgt, don) in PAIRS.items():
            for cn, (lo, hi, s) in C.items():
                st.update(mode="swap", donor=D[don], cond=(lo, hi, masks[s]))
                row["swap"][f"{p}|{cn}"] = R.margins([T[tgt]])[0]["m"]
        st["mode"] = None
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        c += 1
        if c in (1, 3) or c % 10 == 0:
            s = time.time() - t0
            print(f"{c}/{len(obs) - len(done)}  {s:.0f}s  (total about {s / c * (len(obs) - len(done)) / 60:.0f} min)", flush=True)


# ---- analysis --------------------------------------------------------------------------------------
def analyse(out):
    rows = [json.loads(x) for f in sorted(out.glob("swap_*.jsonl")) for x in f.read_text().splitlines()]
    x = np.array([r["base"]["pending"] for r in rows])
    g, pid = np.array([r["q"] for r in rows]), np.array([r["i"] for r in rows])
    rng, pats = np.random.default_rng(0), np.unique(pid)
    W = [np.ones(len(rows))]
    for _ in range(NBOOT):
        cnt = dict(zip(*np.unique(rng.choice(pats, len(pats)), return_counts=True)))
        W.append(np.array([cnt.get(p, 0) for p in pid], float))

    def k(y, w):
        a = b = 0.
        for q in np.unique(g):
            m = (g == q) & (w > 0)
            if m.sum() < 3:
                continue
            xc = x[m] - np.average(x[m], weights=w[m])
            a += (w[m] * xc * y[m]).sum()
            b += (w[m] * xc * xc).sum()
        return a / b if b else np.nan
    txt = []

    def say(s=""):
        txt.append(s)
        print(s)

    say(f"{len(rows)} patient-questions. k = share of the start kept (1 kept, 0 lost) [95% CI, patients resampled]; "
        "move = mean answer - mean S0.")
    say("\nNo swap:")
    for n in rows[0]["base"]:
        y = np.array([r["base"][n] for r in rows])
        lo, hi = np.nanpercentile([k(y, w) for w in W[1:]], [2.5, 97.5])
        say(f"  {n:10s} {k(y, W[0]):+.2f} [{lo:+.2f}, {hi:+.2f}]  move {(y - x).mean():+.2f}")
    say("\nCheck: all layers swapped must equal the donor. Largest difference in logits per pair:")
    for p, (_, d) in PAIRS.items():
        say(f"  {p:8s} {max(abs(r['swap'][p + '|all'] - r['base'][d]) for r in rows):.3f}")
    conds = [c.split("|")[1] for c in rows[0]["swap"] if c.startswith("match|")]
    say("\nk after the swap (move in brackets). Target <- donor:")
    say(f"{'condition':16s}" + "".join(f"{p + ' ' + t + '<-' + d:>28s}" for p, (t, d) in PAIRS.items()))
    for c in conds:
        cells = []
        for p in PAIRS:
            y = np.array([r["swap"][f"{p}|{c}"] for r in rows])
            lo, hi = np.nanpercentile([k(y, w) for w in W[1:]], [2.5, 97.5])
            cells.append(f"{k(y, W[0]):+.2f} [{lo:+.2f},{hi:+.2f}] ({(y - x).mean():+.1f})")
        say(f"{c:16s}" + "".join(f"{s:>28s}" for s in cells))
    (out / "REPORT.txt").write_text("\n".join(txt) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--margins", default="results/attractor/scope_qwen35/margins.json")
    ap.add_argument("--out", default="results/attractor/origin_qwen35")
    ap.add_argument("--pool", default="data/sigmoid_pool.jsonl")
    ap.add_argument("--per", type=int, default=25, help="patients per asked disease")
    ap.add_argument("--limit", type=int, default=0, help="patient-questions in total (smoke test)")
    ap.add_argument("--shard", default="0/1", help="k/n: this process does every n-th patient-question from k")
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
