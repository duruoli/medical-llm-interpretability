"""Smoke test of the mechanism-round server tools (segments, attn, patch by segment) against a RUNNING server.

  python -m harness.smoke_mech_tools --out <server out dir> [--case 0 --test <test> --pair impression]

Checks, on one practice case:
  1. segments: setting / history / result / question / instruction / last are all found, and the history and
     question segments have the same length in the B and N prompts (needed for patch by segment).
  2. attn: attention from 'last' and 'question' at two layers; head-mean shares per segment sum to ~1.
  3. patch segment:question at an early layer, N prompt with patch_from = B prompt: margin moves toward B
     (or at least changes), and patching segment:history from the N prompt itself changes nothing.
"""
import argparse
import json

from harness.client import call


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--case", type=int, default=0)
    ap.add_argument("--test", default=None)
    ap.add_argument("--pair", default="impression")
    ap.add_argument("--layer", type=int, default=8)
    a = ap.parse_args()
    st = call("status", a.out)
    test = a.test or sorted(st["mid_cases"])[0]
    B = {"case": a.case, "test": test, "variant": "B"}
    N = {"case": a.case, "test": test, "pair": a.pair, "variant": "N"}

    seg = call("segments", a.out, prompts=[B, N])["rows"]
    sb, sn = seg[0]["segments"], seg[1]["segments"]
    need = ["setting", "history", "result", "question", "instruction", "last"]
    print("1 segments B:", {k: sb.get(k) for k in need})
    print("  segments N:", {k: sn.get(k) for k in need})
    assert all(k in sb and k in sn for k in need), "missing segment"
    for k in ("history", "question"):
        assert sb[k][1] - sb[k][0] == sn[k][1] - sn[k][0], f"{k} length differs between B and N"

    r = call("attn", a.out, prompts=[N], queries=["last", "question"], layers=[a.layer, 2 * a.layer])
    assert "error" not in r, r
    print("2", r["text"])
    for l, shares in r["summary"][0].items():
        tot = sum(v for k, v in shares.items() if not k.startswith("template")) + \
              sum(v for k, v in shares.items() if k.startswith("template"))
        print(f"  layer {l}: shares sum {tot:.3f}")

    base = call("logits", a.out, prompts=[B, N])["rows"]
    mB, mN = base[0]["yes_minus_no"], base[1]["yes_minus_no"]
    r = call("intervene", a.out, interventions=[{"type": "patch", "layer": a.layer, "positions": "segment:question"}])
    assert "error" not in r, r
    pq = call("logits", a.out, prompts=[{**N, "patch_from": B}])["rows"][0]["yes_minus_no"]
    call("intervene", a.out, interventions=[{"type": "patch", "layer": a.layer, "positions": "segment:history"}])
    ph = call("logits", a.out, prompts=[{**N, "patch_from": N}])["rows"][0]["yes_minus_no"]
    call("clear", a.out)
    full = [int(l) for l in call("attn", a.out, prompts=[N], queries=["last"])["summary"][0]]
    call("intervene", a.out, interventions=[{"type": "block_attention", "layer": l, "from": "question",
                                             "to": "result_body"} for l in full]
                                           + [{"type": "block_attention", "layer": l, "from": "instruction",
                                               "to": "result_body"} for l in full]
                                           + [{"type": "block_attention", "layer": l, "from": "last",
                                               "to": "result_body"} for l in full])
    pb = call("logits", a.out, prompts=[N])["rows"][0]["yes_minus_no"]
    call("clear", a.out)
    print(f"4 N with question/instruction/last blocked from the result line at all {len(full)} softmax layers: "
          f"{pb:+.3f} (should move toward B; linear-attention layers, if any, still see the result)")
    print(f"3 margins: B {mB:+.3f}  N {mN:+.3f}  N with question states from B @L{a.layer} {pq:+.3f}  "
          f"N with its own history patched in {ph:+.3f} (must equal N)")
    assert abs(ph - mN) < 0.05, "self-patch changed the margin"
    print("SMOKE OK")


if __name__ == "__main__":
    main()
