"""Qwen3.5-9B: "X is likely." keeps 0.54 of the start, "X is unlikely." only 0.13. Where does that difference arise?
(PLAN_attractor §3.6.4.) The two lines differ in one word; everything after the word ("tail") has identical tokens.

Part path   attention outputs on the tail taken from the other line (same patient): which layers and tokens carry the difference?
            All layers + whole tail is a complete cut (must equal the donor; checked).
Part cross  residual stream on the tail, after layer L, from ANOTHER patient and the OTHER line. Answer regressed on both starts:
            source = how much of the other patient's start, in the state written under the other verdict, reaches the answer.
Part dla    what each layer's attention / MLP writes at the last token into logit(Yes) - logit(No): slope on S0 per line.

Written before the run
  state    the start is already damaged in the tail states: yes <- no: source about 0 ; no <- yes: source clearly > 0
  reading  the states are fine, but later layers under "unlikely" do not use them: yes <- no: source > 0 ; no <- yes: about 0

  python -m harness.verdict_test --margins margins.json --out out --shard 0/2
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from harness.origin_test import line_text, pick
from harness.scope_test import ASK, history, prompt

SEGS = ("dot", "pre", "name", "post", "tmpl")          # parts of the tail: end of the result line, question, ..., template
CL = (11, 13, 14, 15, 16, 17, 19, 21, 23, 25, 27)
DIRS = {"yes<-no": ("own_yes", "own_no"), "no<-yes": ("own_no", "own_yes")}
NBOOT = 500


def conditions(nl):
    C = {"none": None, "all": (0, nl - 1, None)}
    C |= {f"upto:{L}": (0, L, None) for L in (7, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 23, 25)}
    C |= {f"one:{L}": (L, L, None) for L in range(11, 24)}
    C |= {f"window:{a}-{b}": (a, b, None) for a, b in ((12, 13), (14, 16), (16, 18), (14, 18), (19, 23), (24, nl - 1))}
    C |= {f"seg:{a}-{b}:{s}": (a, b, s) for a, b in ((0, 13), (14, 18)) for s in SEGS}
    return C


def run(a, items, out):
    import torch
    from harness.diagnose import Runner
    R = Runner(a.model, a.device, 1)
    obs = pick(json.loads(Path(a.margins).read_text()), a.per)
    rng, src = np.random.default_rng(0), {}
    for q in ASK:
        v = [i for k, i in obs if k == q]
        p = rng.permutation(len(v))
        src |= {(q, v[p[j]]): v[p[(j + 1) % len(v)]] for j in range(len(v))}          # one cycle: never the patient itself
    k, n = map(int, a.shard.split("/"))
    obs = (obs[::max(1, len(obs) // a.limit)][:a.limit] if a.limit else obs)[k::n]
    st = {"n": 0, "save": None, "put": None}             # put(kind, layer, h) -> new h or None
    nl = R.cfg.num_hidden_layers

    def hook(kind, L):
        def f(m, args, o):
            h = o[0] if isinstance(o, tuple) else o
            if st["save"] is not None:
                st["save"][kind, L] = h[0, -st["n"]:].clone()
            new = st["put"](kind, L, h) if st["put"] else None
            return None if new is None else (new, *o[1:]) if isinstance(o, tuple) else new
        return f
    for name, m in R.hf.named_modules():
        if "visual" in name:
            continue
        if g := re.fullmatch(r".*\.layers\.(\d+)\.(self_attn|linear_attn|mlp)", name):
            m.register_forward_hook(hook("mlp" if g[2] == "mlp" else "att", int(g[1])))
        elif g := re.fullmatch(r".*\.layers\.(\d+)", name):
            m.register_forward_hook(hook("res", int(g[1])))
        elif re.fullmatch(r"(.*\.)?norm", name) and "layers" not in name:
            norm = m
            m.register_forward_pre_hook(lambda m, args: st["save"].__setitem__(("fin", 0), args[0][0, -1].clone()) if st["save"] is not None else None)
    head = R.hf.get_output_embeddings().weight
    direction = (head[R.yn[0]] - head[R.yn[1]]).float().detach()

    def tail(text, q):
        full = R.chat(text)
        enc = R.tok(full, add_special_tokens=False, return_offsets_mapping=True)
        r0 = full.rindex("New test result:\n")
        w = max(full.index("likely.", r0), 0) + len("likely")
        s, n0 = full.rindex("Does this patient have "), full.index(ASK[q], full.rindex("Does this patient have "))
        n1, e = n0 + len(ASK[q]), full.index("Answer Yes or No only.", s) + 22
        ids, part = [], []
        for t, (u, v) in zip(enc.input_ids, enc.offset_mapping):
            if u >= w:
                ids.append(t)
                part.append("tmpl" if u >= e else "post" if u >= n1 else "name" if v > n0 else "pre" if u >= s else "dot")
        return ids, part

    def forward(text, save=False, put=None):
        st.update(save={} if save else None, put=put)
        m = R.margins([text])[0]["m"]
        s, st["save"], st["put"] = st["save"], None, None
        return m, s
    C = conditions(nl)
    fh, t0 = (out / f"verdict_{k}of{n}.jsonl").open("w"), time.time()
    for c, (q, i) in enumerate(obs, 1):
        T = {x: prompt(history(items[i]["tests"]["ct_appendix"]["B"]), line_text(q, x), q) for x in ("pending", "own_yes", "own_no")}
        ids, part = tail(T["own_yes"], q)
        assert tail(T["own_no"], q) == (ids, part), "the tokens after the verdict word differ"
        st["n"] = len(ids)
        mask = {s: torch.tensor([p == s for p in part], device=R.device) for s in SEGS}
        mask[None] = torch.ones(len(ids), dtype=torch.bool, device=R.device)
        row = {"q": q, "i": i, "src": src[q, i], "base": {}, "path": {}, "cross": {}, "dla": {}}
        D = {}
        for x in T:
            row["base"][x], S = forward(T[x], save=True)
            D[x] = S
            fin = S["fin", 0].float()
            scale = ((1 + norm.weight.float().detach()) * direction) / fin.pow(2).mean().add(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))).sqrt()
            row["dla"][x] = {f"{kd}{L}": float(S[kd, L][-1].float() @ scale) for kd in ("att", "mlp") for L in range(nl)}
            row["dla"][x]["total"] = float(fin @ scale)
        for d, (t, dn) in DIRS.items():
            for cn, spec in C.items():
                def put(kd, L, h, spec=spec, dn=dn):
                    if spec is None or kd != "att" or not spec[0] <= L <= spec[1]:
                        return None
                    h = h.clone()
                    h[0, -st["n"]:][mask[spec[2]]] = D[dn]["att", L][mask[spec[2]]]
                    return h
                row["path"][f"{d}|{cn}"] = forward(T[t], put=put)[0]
        j = src[q, i]
        for d, (t, dn) in DIRS.items():
            S = forward(prompt(history(items[j]["tests"]["ct_appendix"]["B"]), line_text(q, dn), q), save=True)[1]
            for L0 in CL:
                def put(kd, L, h, L0=L0, S=S):
                    if kd != "res" or L != L0:
                        return None
                    h = h.clone()
                    h[0, -st["n"]:] = S["res", L0]
                    return h
                row["cross"][f"{d}|{L0}"] = forward(T[t], put=put)[0]
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        if c in (1, 3) or c % 10 == 0:
            s = time.time() - t0
            print(f"{c}/{len(obs)}  {s:.0f}s  (total about {s / c * len(obs) / 60:.0f} min)", flush=True)


def analyse(out):
    rows = [json.loads(v) for f in sorted(out.glob("verdict_*.jsonl")) for v in f.read_text().splitlines()]
    S0 = {(r["q"], r["i"]): r["base"]["pending"] for r in rows}
    rows = [r for r in rows if (r["q"], r["src"]) in S0]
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
    ci = lambda b: f"{b[0]:+.2f} [{np.percentile(b[1:], 2.5):+.2f},{np.percentile(b[1:], 97.5):+.2f}]"      # noqa: E731
    say(f"{len(rows)} cases. k = share of the start kept; move = mean answer - mean S0.")
    for x in rows[0]["base"]:
        y = np.array([r["base"][x] for r in rows])
        say(f"  no swap {x:8s} k {ci(np.array([fit(y, w)[0] for w in W]))}  move {(y - own).mean():+.2f}")
    say("\nCheck: whole tail, all layers must equal the donor. Largest difference: " +
        ", ".join(f"{d} {max(abs(r['path'][d + '|all'] - r['base'][dn]) for r in rows):.3f}" for d, (_, dn) in DIRS.items()))
    say(f"\nPART path: k (move) after taking the attention outputs on the tail from the other line.\n{'condition':18s}" + "".join(f"{d:>34s}" for d in DIRS))
    for c in [c.split("|")[1] for c in rows[0]["path"] if c.startswith("yes<-no|")]:
        cells = []
        for d in DIRS:
            y = np.array([r["path"][f"{d}|{c}"] for r in rows])
            cells.append(f"{ci(np.array([fit(y, w)[0] for w in W]))} ({(y - own).mean():+.1f})")
        say(f"{c:18s}" + "".join(f"{v:>34s}" for v in cells))
    say("\nPART cross: whole tail after layer L from another patient under the other line. Answer follows own / source start [CI of source]:")
    say(f"  {'L':>3s}" + "".join(f"{d:>34s}" for d in DIRS))
    for L in CL:
        c = []
        for d in DIRS:
            B = np.array([fit([r["cross"][f"{d}|{L}"] for r in rows], w, True) for w in W])
            c.append(f"{B[0, 0]:+.2f} / {ci(B[:, 1])}")
        say(f"  {L:3d}" + "".join(f"{v:>34s}" for v in c))
    say("\nPART dla: slope on S0 of what each layer writes into logit(Yes) - logit(No) at the last token (total = the whole answer).")
    lines = list(rows[0]["dla"])
    sl = {(x, k): fit([r["dla"][x][k] for r in rows], W[0])[0] for x in lines for k in rows[0]["dla"][x]}
    say(f"  {'layer':6s}" + "".join(f"{x + ' att/mlp':>24s}" for x in lines))
    for L in range(10, len([k for k in rows[0]["dla"][lines[0]] if k.startswith("att")])):
        say(f"  {L:<6d}" + "".join("{:>24s}".format(f"{sl[x, f'att{L}']:+.2f} / {sl[x, f'mlp{L}']:+.2f}") for x in lines))
    say("  total " + "".join(f"{sl[x, 'total']:>+24.2f}" for x in lines))
    (out / "REPORT.txt").write_text("\n".join(txt) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--margins", default="results/attractor/scope_qwen35/margins.json")
    ap.add_argument("--out", default="results/attractor/verdict_qwen35")
    ap.add_argument("--pool", default="data/sigmoid_pool.jsonl")
    ap.add_argument("--per", type=int, default=25)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.analyse_only:
        return analyse(out)
    from harness.diagnose import build_items
    run(a, build_items(a.pool, 0), out)


if __name__ == "__main__":
    main()
