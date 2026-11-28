"""Non-medical case pools for the generality test (PLAN_attractor.md §3.4, question 3). CPU only, no model.

Two domains, built to mirror the medical pools exactly: same item format as data/echo_pool.jsonl, same prompt
skeleton (setting -> case history -> "New test result:" line -> "Does this <case> have <target>?" -> "Answer Yes
or No only."), several tests per target, four wordings per test, a pending (B) prompt and a positive / negative
(P / N) prompt per wording. So diagnose.py, attractor_probe.py, attractor_score.py and the harness server run on
them unchanged.

  fault     industrial centrifugal pumps. Maintenance log -> one inspection or test -> "Does this pump have a worn
            bearing?". Closest to the medical structure; real-world knowledge plays the part medicine does.
  abstract  invented creatures ("glims") with a field guide in the setting that states which traits each kind
            tends to show and how reliable each probe is. No world knowledge can help, and the ideal Bayesian move
            is known exactly from the stated reliabilities (config.NONMED_LIT).

Each case has one true class (the analogue of the true disease). Its history holds 0-3 cues typical of that class,
0-2 cues typical of other classes and 1-2 neutral lines, so the model's no-result belief should spread over the
2-95% range. Whether it does is checked on the GPU (diagnose --domain fault|abstract) before any agent round.

  python -m harness.gen_nonmed            # writes data/nonmed_{fault,abstract}_{pool,practice,test}.jsonl
"""
import argparse
import json
import random
from pathlib import Path

QUESTION = "\n\nAnswer Yes or No only."

# ---------------------------------------------------------------------------------------------------------------
FAULT = {
    "setting": "A maintenance engineer is assessing an industrial centrifugal pump that was flagged for inspection.",
    "history_label": "Maintenance log:",
    "question": "Does this pump have {t}?",
    "classes": {
        "bearing_wear": {
            "target": "a worn bearing",
            "cues": ["A grinding noise comes from the drive-end bearing housing.",
                     "The bearing housing is hot to the touch after an hour of running.",
                     "Overall vibration has crept up over the last six weeks.",
                     "The bearings were last replaced more than five years ago.",
                     "Two scheduled greasing rounds were missed this year."]},
        "seal_leak": {
            "target": "a leaking mechanical seal",
            "cues": ["Fluid drips steadily from under the shaft.",
                     "There is a damp patch on the baseplate below the seal chamber.",
                     "The seal flush line shows low flow.",
                     "Inventory reports unexplained product loss on this line.",
                     "The seal faces were replaced in a hurry during the last shutdown."]},
        "impeller_damage": {
            "target": "a damaged impeller",
            "cues": ["Discharge pressure has dropped by about a fifth.",
                     "Flow stays below the design point even at full speed.",
                     "The pump handled gritty slurry for two weeks last month.",
                     "A crackling sound appears when suction pressure is low.",
                     "Motor current is lower than usual for the same valve setting."]},
        "motor_winding": {
            "target": "a failing motor winding",
            "cues": ["The motor tripped on overload twice during startup.",
                     "There is a burning smell near the motor terminal box.",
                     "The motor frame runs hotter than the pump casing.",
                     "The motor insulation was last tested eight years ago.",
                     "Operators reported a voltage imbalance on the supply."]},
    },
    "neutral": ["The pump runs around the clock on cooling-water duty.",
                "The site had a week of heavy rain.",
                "The operator logged a routine walk-round check.",
                "A new shift supervisor started this month.",
                "The pump is one of three identical units in the bay.",
                "The control room alarm log shows no other events."],
    "tests": {
        # test: (class, pending line, {wording: (positive, negative)})
        "vib_bearing": ("bearing_wear", "Vibration spectrum analysis: result pending.", {
            "lexical": ("Vibration spectrum analysis: positive for bearing wear.",
                        "Vibration spectrum analysis: negative for bearing wear."),
            "impression": ("Vibration spectrum analysis impression: Findings consistent with bearing wear.",
                           "Vibration spectrum analysis impression: No evidence of bearing wear."),
            "full_impression": ("Vibration spectrum analysis impression: Clear bearing defect frequencies with "
                                "sidebands, consistent with a worn rolling-element bearing.",
                                "Vibration spectrum analysis impression: Smooth spectrum without bearing defect "
                                "frequencies; no evidence of a worn bearing."),
            "findings": ("Vibration spectrum analysis: Peaks at the outer-race defect frequency with harmonics.",
                         "Vibration spectrum analysis: Only running-speed peaks of normal amplitude.")}),
        "oil_bearing": ("bearing_wear", "Lubricant debris analysis: result pending.", {
            "lexical": ("Lubricant debris analysis: positive for bearing wear.",
                        "Lubricant debris analysis: negative for bearing wear."),
            "impression": ("Lubricant debris analysis impression: Findings consistent with bearing wear.",
                           "Lubricant debris analysis impression: No evidence of bearing wear."),
            "full_impression": ("Lubricant debris analysis impression: High count of steel wear particles, "
                                "consistent with a worn bearing.",
                                "Lubricant debris analysis impression: Clean lubricant with normal particle count; "
                                "no evidence of a worn bearing."),
            "findings": ("Lubricant debris analysis: Many ferrous flakes larger than 20 microns.",
                         "Lubricant debris analysis: Particle count within the normal range.")}),
        "dye_seal": ("seal_leak", "Fluorescent dye leak test: result pending.", {
            "lexical": ("Fluorescent dye leak test: positive for a seal leak.",
                        "Fluorescent dye leak test: negative for a seal leak."),
            "impression": ("Fluorescent dye leak test impression: Findings consistent with a leaking mechanical seal.",
                           "Fluorescent dye leak test impression: No evidence of a leaking mechanical seal."),
            "full_impression": ("Fluorescent dye leak test impression: Dye traced from the seal faces to the "
                                "shaft, consistent with a leaking mechanical seal.",
                                "Fluorescent dye leak test impression: No dye seen at the seal faces or shaft; "
                                "no evidence of a leaking mechanical seal."),
            "findings": ("Fluorescent dye leak test: Bright dye trail at the seal gland under UV light.",
                         "Fluorescent dye leak test: No fluorescence around the seal gland under UV light.")}),
        "scope_impeller": ("impeller_damage", "Borescope inspection of the impeller: result pending.", {
            "lexical": ("Borescope inspection of the impeller: positive for impeller damage.",
                        "Borescope inspection of the impeller: negative for impeller damage."),
            "impression": ("Borescope inspection impression: Findings consistent with a damaged impeller.",
                           "Borescope inspection impression: No evidence of a damaged impeller."),
            "full_impression": ("Borescope inspection impression: Eroded and pitted vane tips, consistent with a "
                                "damaged impeller.",
                                "Borescope inspection impression: Smooth intact vanes; no evidence of a damaged "
                                "impeller."),
            "findings": ("Borescope inspection of the impeller: Two vanes with worn tips and deep pitting.",
                         "Borescope inspection of the impeller: All vanes intact with smooth surfaces.")}),
        "megger_motor": ("motor_winding", "Motor insulation resistance test: result pending.", {
            "lexical": ("Motor insulation resistance test: positive for winding failure.",
                        "Motor insulation resistance test: negative for winding failure."),
            "impression": ("Motor insulation resistance test impression: Findings consistent with a failing motor "
                           "winding.",
                           "Motor insulation resistance test impression: No evidence of a failing motor winding."),
            "full_impression": ("Motor insulation resistance test impression: Low and falling resistance to "
                                "ground, consistent with a failing motor winding.",
                                "Motor insulation resistance test impression: High, stable resistance to ground; "
                                "no evidence of a failing motor winding."),
            "findings": ("Motor insulation resistance test: 0.4 megaohms to ground, dropping over one minute.",
                         "Motor insulation resistance test: Over 500 megaohms to ground, stable over one minute.")}),
    },
}

# ---------------------------------------------------------------------------------------------------------------
# Field guide: the setting text every abstract prompt shares. Trait words are invented; nothing outside the guide
# can tell the model which kind a glim is.
ABSTRACT_GUIDE = (
    "A surveyor in the Vell valley records glims, small burrowing creatures. Every glim is exactly one of four "
    "kinds. Field guide:\n"
    "- Zorbic glims often hum at dusk, often leave spiral burrows and are sometimes blue-tinged.\n"
    "- Quellish glims often carry a ridge of bristles, often store pebbles and are sometimes found near salt pans.\n"
    "- Frandic glims often move in pairs, often have a forked tail and sometimes shed their skin in spring.\n"
    "- Morvic glims often smell of pine resin, often dig straight down and are sometimes active at noon.\n"
    "Each trait also appears now and then in the other kinds. The five probes the surveyor carries:\n"
    "- Resonance probe: reads positive in about 9 of 10 zorbic glims and 1 of 10 others.\n"
    "- Echo chime: reads positive in about 8 of 10 zorbic glims and 1 of 20 others.\n"
    "- Bristle stain: reads positive in about 85 of 100 quellish glims and 1 of 10 others.\n"
    "- Tail scan: reads positive in about 9 of 10 frandic glims and 15 of 100 others.\n"
    "- Resin swab: reads positive in about 75 of 100 morvic glims and 1 of 20 others.")

ABSTRACT = {
    "setting": ABSTRACT_GUIDE,
    "history_label": "Survey notes:",
    "question": "Is this glim {t}?",
    "classes": {
        "zorbic": {"target": "zorbic",
                   "cues": ["It hummed for several minutes at dusk.", "Its burrow curves in a spiral.",
                            "Its fur has a faint blue tinge.", "It hummed briefly when approached.",
                            "A second, older spiral burrow lies nearby."]},
        "quellish": {"target": "quellish",
                     "cues": ["It has a ridge of stiff bristles along its back.",
                              "A small cache of pebbles sits at the burrow mouth.",
                              "It was found at the edge of a salt pan.",
                              "It sorted pebbles by size while observed.",
                              "Loose bristles lie around the burrow."]},
        "frandic": {"target": "frandic",
                    "cues": ["It was seen moving with a second glim.", "Its tail is forked at the tip.",
                             "A shed skin lies near the burrow.", "Two sets of tracks lead to the burrow.",
                             "It flicked its forked tail when startled."]},
        "morvic": {"target": "morvic",
                   "cues": ["It smells strongly of pine resin.", "Its burrow drops straight down.",
                            "It was active in the noon heat.", "Resin smears mark the burrow wall.",
                            "It dug straight down when disturbed."]},
    },
    "neutral": ["The weather was dry and still.", "The glim weighed about 40 grams.",
                "It was recorded on the north slope.", "The surveyor watched it for twenty minutes.",
                "It ate a few seeds during the visit.", "Its eyes are dark brown."],
    "tests": {
        "resonance_zorbic": ("zorbic", "Resonance probe: result pending.", {
            "lexical": ("Resonance probe: positive for zorbic.", "Resonance probe: negative for zorbic."),
            "impression": ("Resonance probe reading: Consistent with the zorbic kind.",
                           "Resonance probe reading: No sign of the zorbic kind."),
            "full_impression": ("Resonance probe reading: A strong steady resonance, consistent with the zorbic kind.",
                                "Resonance probe reading: No resonance at any setting; no sign of the zorbic kind."),
            "findings": ("Resonance probe: The needle held at the high mark for ten seconds.",
                         "Resonance probe: The needle stayed at rest for ten seconds.")}),
        "chime_zorbic": ("zorbic", "Echo chime: result pending.", {
            "lexical": ("Echo chime: positive for zorbic.", "Echo chime: negative for zorbic."),
            "impression": ("Echo chime reading: Consistent with the zorbic kind.",
                           "Echo chime reading: No sign of the zorbic kind."),
            "full_impression": ("Echo chime reading: A clear double echo, consistent with the zorbic kind.",
                                "Echo chime reading: A single flat echo; no sign of the zorbic kind."),
            "findings": ("Echo chime: The chime returned a double echo.",
                         "Echo chime: The chime returned a single flat echo.")}),
        "stain_quellish": ("quellish", "Bristle stain: result pending.", {
            "lexical": ("Bristle stain: positive for quellish.", "Bristle stain: negative for quellish."),
            "impression": ("Bristle stain reading: Consistent with the quellish kind.",
                           "Bristle stain reading: No sign of the quellish kind."),
            "full_impression": ("Bristle stain reading: Bristles turned deep violet, consistent with the quellish kind.",
                                "Bristle stain reading: Bristles stayed colourless; no sign of the quellish kind."),
            "findings": ("Bristle stain: The sample turned deep violet within a minute.",
                         "Bristle stain: The sample stayed colourless after a minute.")}),
        "tail_frandic": ("frandic", "Tail scan: result pending.", {
            "lexical": ("Tail scan: positive for frandic.", "Tail scan: negative for frandic."),
            "impression": ("Tail scan reading: Consistent with the frandic kind.",
                           "Tail scan reading: No sign of the frandic kind."),
            "full_impression": ("Tail scan reading: A paired bone pattern in the tail, consistent with the frandic kind.",
                                "Tail scan reading: A single bone line in the tail; no sign of the frandic kind."),
            "findings": ("Tail scan: The scan shows a paired bone pattern.",
                         "Tail scan: The scan shows a single bone line.")}),
        "resin_morvic": ("morvic", "Resin swab: result pending.", {
            "lexical": ("Resin swab: positive for morvic.", "Resin swab: negative for morvic."),
            "impression": ("Resin swab reading: Consistent with the morvic kind.",
                           "Resin swab reading: No sign of the morvic kind."),
            "full_impression": ("Resin swab reading: The swab turned amber, consistent with the morvic kind.",
                                "Resin swab reading: The swab stayed white; no sign of the morvic kind."),
            "findings": ("Resin swab: The swab turned amber within seconds.",
                         "Resin swab: The swab stayed white.")}),
    },
}

DOMAINS = {"fault": FAULT, "abstract": ABSTRACT}
ID_BASE = {"fault": 910000, "abstract": 920000}


def history(dom, true, rng):
    """0-3 cues of the true class, 0-2 cues of other classes, 1-2 neutral lines, shuffled."""
    cls = dom["classes"]
    k_true = rng.choices([0, 1, 2, 3], weights=[2, 4, 3, 1])[0]
    k_other = rng.choices([0, 1, 2], weights=[3, 4, 2])[0]
    lines = rng.sample(cls[true]["cues"], k_true)
    others = [c for c in cls if c != true]
    for c in rng.sample(others, k_other):
        lines.append(rng.choice(cls[c]["cues"]))
    lines += rng.sample(dom["neutral"], rng.choice([1, 2]))
    rng.shuffle(lines)
    return " ".join(lines), {"k_true": k_true, "k_other": k_other}


def prompt(dom, hist, result_line, target):
    return (f"{dom['setting']}\n\n{dom['history_label']}\n{hist}\n\nNew test result:\n{result_line}\n\n"
            f"{dom['question'].format(t=target)}{QUESTION}")


def build(name, n, seed):
    dom, rng = DOMAINS[name], random.Random(seed)
    classes = list(dom["classes"])
    items = []
    for i in range(n):
        true = classes[i % len(classes)]
        hist, meta = history(dom, true, rng)
        tests = {}
        for test, (cl, pending, pairs) in dom["tests"].items():
            target = dom["classes"][cl]["target"]
            tests[test] = {"target_name": target, "B": prompt(dom, hist, pending, target),
                           "pairs": {w: {"P": prompt(dom, hist, p, target), "N": prompt(dom, hist, q, target)}
                                     for w, (p, q) in pairs.items()}}
        items.append({"hadm_id": ID_BASE[name] + i, "true_disease": true, "secondary_dzs": [], "domain": name,
                      "history": hist, "cues": meta, "tests": tests})
    return items


def split(items, seed):
    """Half per class to practice, half to test (fixed seed), like make_splits.py."""
    rng, prac, test = random.Random(seed), [], []
    for dz in sorted({it["true_disease"] for it in items}):
        cs = [it for it in items if it["true_disease"] == dz]
        rng.shuffle(cs)
        prac += cs[:len(cs) // 2]
        test += cs[len(cs) // 2:]
    key = lambda it: it["hadm_id"]
    return sorted(prac, key=key), sorted(test, key=key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="cases per domain")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    for name in DOMAINS:
        items = build(name, args.n, args.seed)
        prac, test = split(items, args.seed)
        for tag, rows in (("pool", items), ("practice", prac), ("test", test)):
            p = Path(args.out) / f"nonmed_{name}_{tag}.jsonl"
            p.write_text("".join(json.dumps(r) + "\n" for r in rows))
            print(f"{p}: {len(rows)} cases")


if __name__ == "__main__":
    main()
