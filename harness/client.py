"""Command-line client for harness.server.

  python -m harness.client status
  python -m harness.client score
  python -m harness.client apply /scratch/dlf8982/harness/work/my_edit.pt [--scale 0.5] [--arm B_translate] [--note "..."]
  python -m harness.client reset
  python -m harness.client logits prompts.json [--top-k 5]
  python -m harness.client acts spec.json          # {"prompts": [...], "modules": [...], "positions": "last", "kind": "output"}
  python -m harness.client weights NAME [NAME ...]
  python -m harness.client intervene spec.json     # {"interventions": [...], "freeze": [...]} (diagnostic hooks)
  python -m harness.client clear                   # remove all interventions
  python -m harness.client attrib spec.json        # {"prompts": [...], "units": ["m24", "a27"]} -> per-block contributions
  python -m harness.client segments prompts.json   # token ranges of setting / history / result / question / last (free)
  python -m harness.client attn spec.json          # {"prompts": [...], "queries": ["last", "question"], "layers": [8, 12]}
                                                   #  -> attention weights from those positions to every token
Patch by segment: {"type": "patch", "layer": 8, "positions": "segment:question"} with each prompt's "patch_from"
replaces that segment's states with the source prompt's (the segment text must be identical in both).

prompts.json = a JSON list of prompts, each {"case": i, "test": t, "variant": "B"},
{"case": i, "test": t, "pair": p, "variant": "P"|"N"}, or {"text": "..."}.
From Python:  from harness.client import call;  call("logits", prompts=[...])
"""
import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

OUT = Path("/scratch/dlf8982/harness")


def call(cmd, out=OUT, **req):
    port = json.loads((Path(out) / "server.json").read_text())["port"]
    r = urllib.request.Request(f"http://127.0.0.1:{port}/{cmd}", data=json.dumps(req).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=7200) as f:
            return json.loads(f.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["status", "score", "apply", "reset", "logits", "acts", "weights",
                                    "intervene", "clear", "attrib", "segments", "attn"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--note", default="")
    ap.add_argument("--arm", default="", help="edit arm (config.ARMS); the server rejects parameters outside it")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--out", default=str(OUT), help="harness output dir (holds server.json)")
    a = ap.parse_args()

    if a.cmd == "apply":
        req = {"path": str(Path(a.args[0]).resolve()), "scale": a.scale, "note": a.note, "arm": a.arm}
    elif a.cmd == "logits":
        req = {"prompts": json.loads(Path(a.args[0]).read_text()), "top_k": a.top_k}
    elif a.cmd == "segments":
        req = {"prompts": json.loads(Path(a.args[0]).read_text())}
    elif a.cmd in ("acts", "intervene", "attrib", "attn"):
        req = json.loads(Path(a.args[0]).read_text())
    elif a.cmd == "weights":
        req = {"names": a.args}
    else:
        req = {}
    res = call(a.cmd, a.out, **req)
    if "error" in res:
        print("ERROR:", res["error"], file=sys.stderr)
        sys.exit(1)
    print(res["text"] if "text" in res else json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
