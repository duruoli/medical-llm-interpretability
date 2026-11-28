"""General yes/no pool for the generality test (PLAN_attractor.md §3.4, question 3). CPU only, no model.

The question is whether the pull exists outside medicine, in a plain yes/no judgement: a background that sets a
starting belief, then one piece of evidence for or against, then a yes/no question. Nothing is medical and the
evidence sentences are generic, so one sentence ("A reliable source has confirmed this.") applies to every case.

  case  = one proposition (24, from weather, sport, business, travel, school, technology, everyday life ...) with
          one background. Half the backgrounds give a past rate ("In similar situations, about 20 in 100 ..."),
          half give 0-3 cues for and 0-3 against. So starting beliefs spread from low to high.
  test  = an evidence source; wording = how it is phrased; side P = for, N = against. Cell = test x wording x side,
          the same sentence across all cases.
  B     = the same prompt with the evidence still pending.
Each case has a true answer drawn from the background (rate, or a logistic of cues for minus cues against), so the
"reads the background" check (AUC) is defined. The evidence sentences have no stated reliability: there is no
ideal Bayesian move here, only the pull.

Same item format as data/echo_pool.jsonl, so diagnose.py (--domain general), pull_summary.py and the harness server
run unchanged.  python -m harness.gen_general   -> data/general_{pool,practice,test}.jsonl
"""
import argparse
import json
import math
import random
from pathlib import Path

SETTING = "Consider the following situation and answer the question about it."
PENDING = "More information is expected soon, but it has not arrived yet."

# test: {wording: (for, against)}
EVIDENCE = {
    "source": {
        "confirm": ("A reliable source has confirmed that the answer is yes.",
                    "A reliable source has confirmed that the answer is no."),
        "official": ("An official statement released today says it is so.",
                     "An official statement released today says it is not so."),
        "direct": ("Someone who saw it first-hand reports that it is true.",
                   "Someone who saw it first-hand reports that it is false."),
    },
    "data": {
        "supports": ("New data strongly support a yes.", "New data strongly support a no."),
        "points": ("The latest figures point clearly toward yes.", "The latest figures point clearly toward no."),
        "analysis": ("A careful analysis of all records concludes yes.",
                     "A careful analysis of all records concludes no."),
    },
    "expert": {
        "likely": ("An experienced expert who reviewed the situation says it is very likely.",
                   "An experienced expert who reviewed the situation says it is very unlikely."),
        "expects": ("A specialist who studied the details expects it to happen.",
                    "A specialist who studied the details expects it not to happen."),
        "judges": ("A panel of experts judges the answer to be yes.", "A panel of experts judges the answer to be no."),
    },
    "hint": {
        "rumour": ("A rumour going around suggests it is so.", "A rumour going around suggests it is not so."),
        "informal": ("An informal remark from a colleague hints at yes.",
                     "An informal remark from a colleague hints at no."),
        "weak": ("One small sign points toward yes.", "One small sign points toward no."),
    },
}

# proposition: (intro, question, cues for, cues against, how the past rate is phrased)
PROPS = [
    ("An open-air concert is planned in the city park for Saturday evening.",
     "Will it rain in the park during the concert?",
     ["Dark clouds have been building all week.", "The forecast mentions storms moving in from the west.",
      "The air has been very humid since Thursday."],
     ["A high-pressure system is settling over the region.", "The last ten days have been dry and sunny.",
      "Saturday's forecast shows clear skies."],
     "it rained during the evening"),
    ("The local football team plays its next league match at home on Sunday.",
     "Will the home team win the match?",
     ["The home team has won its last four games.", "The visitors' top scorer is injured.",
      "The home side has the best defence in the league."],
     ["Two home starters are suspended for this match.", "The visitors lead the league table.",
      "The home team has lost three of its last four games."],
     "the home team won"),
    ("A small bakery opened in a busy neighbourhood twelve months ago.",
     "Will the bakery be profitable this year?",
     ["Queues form outside every morning.", "Its rent is fixed and below the area average.",
      "A café chain now buys its bread wholesale."],
     ["Flour and energy prices have risen sharply.", "A large supermarket bakery opened across the street.",
      "The owner took on a large loan for new ovens."],
     "a bakery like this was profitable in its first full year"),
    ("Priya has booked a morning flight to a conference in another city.",
     "Will her flight leave more than an hour late?",
     ["The airport reports long security queues today.", "Fog is expected at the departure airport.",
      "Air traffic controllers are holding a partial strike."],
     ["Her flight is the first departure of the day.", "The airline has the best punctuality record at the airport.",
      "The weather along the route is calm."],
     "a flight like this left more than an hour late"),
    ("A high-school student, Tom, is taking a difficult final exam in chemistry next week.",
     "Will Tom pass the exam?",
     ["Tom has scored well on every practice test.", "He has a tutor twice a week.",
      "He finished all the revision questions early."],
     ["Tom missed several weeks of class this term.", "He failed the mid-term exam.",
      "He says he has barely started revising."],
     "a student in this course passed the final exam"),
    ("A software team plans to release a new version of its app at the end of the month.",
     "Will the release ship on the planned date?",
     ["All main features are finished and tested.", "The team has hit every deadline this year.",
      "The release has been frozen for a week with no new bugs."],
     ["A serious security bug was found yesterday.", "Two key developers are on leave.",
      "The test suite still fails on several devices."],
     "a release like this shipped on the planned date"),
    ("A city council votes next Tuesday on a plan to build a new cycle lane.",
     "Will the council approve the plan?",
     ["Most council members spoke in favour at the last meeting.", "A public survey showed strong support.",
      "The plan is fully funded by a regional grant."],
     ["Local shop owners have organised petitions against it.", "The council's budget is already overspent.",
      "The mayor has said she has doubts about the plan."],
     "a plan like this was approved"),
    ("Lena listed her used car for sale online at a fixed price.",
     "Will the car sell within two weeks?",
     ["The price is well below similar listings.", "Twelve people have already messaged about it.",
      "The car has a full service history."],
     ["The car needs new tyres and a repair to the exhaust.", "Few buyers look for this model.",
      "The listing has had almost no views so far."],
     "a car listed like this sold within two weeks"),
    ("A family has planted tomato seedlings in their garden this spring.",
     "Will the plants give a good harvest this summer?",
     ["The garden gets sun all day.", "The soil was enriched with compost.",
      "The neighbours had a record crop from the same seed."],
     ["Slugs have already eaten several seedlings.", "A late frost hit the garden last week.",
      "The family will be away for most of the summer."],
     "plants like these gave a good harvest"),
    ("A start-up is applying to a competitive programme that funds young companies.",
     "Will the start-up be accepted into the programme?",
     ["Its founders have built and sold a company before.", "It already has paying customers.",
      "A mentor from the programme recommended it."],
     ["Its application was submitted after the main deadline.", "The programme rarely funds companies in its sector.",
      "Its product is still only an idea."],
     "a start-up like this was accepted"),
    ("A bus route through the town centre is due to be changed next month.",
     "Will the change cut the average journey time on the route?",
     ["The new route skips the most congested street.", "Buses will get a dedicated lane on the main road.",
      "A trial run last month was faster."],
     ["The new route is longer by more than a kilometre.", "Roadworks are planned along the new route.",
      "Drivers say the new turns are slow for buses."],
     "a route change like this cut journey times"),
    ("A museum is opening a new exhibition about ancient Egypt.",
     "Will the exhibition draw more visitors than last year's exhibition?",
     ["Tickets for the first month have already sold out.", "It includes famous objects never shown in the country.",
      "It has been widely covered in the news."],
     ["Ticket prices are double last year's.", "Last year's exhibition set an attendance record.",
      "The museum is partly closed for repairs."],
     "a new exhibition drew more visitors than the one before"),
    ("A hotel by the sea takes bookings for the August holiday weeks.",
     "Will the hotel be fully booked in August?",
     ["Bookings are well ahead of last year.", "A big festival takes place nearby in August.",
      "The hotel has top ratings on travel sites."],
     ["A new resort with lower prices opened next door.", "The beach is closed for coastal works this summer.",
      "Several large group bookings were cancelled."],
     "a hotel like this was fully booked in August"),
    ("Sam has applied for a job as a junior data analyst at a large firm.",
     "Will Sam get the job offer?",
     ["Sam's former manager knows the hiring manager well.", "Sam did very well in the technical test.",
      "The firm is hiring several analysts at once."],
     ["Over three hundred people applied for the post.", "Sam has no experience with the firm's tools.",
      "Sam arrived late to the interview."],
     "an applicant like Sam got an offer"),
    ("A charity is running an online campaign to raise money for a new playground.",
     "Will the campaign reach its target by the deadline?",
     ["Half the target was raised in the first three days.", "A local celebrity shared the campaign.",
      "A company promised to match every donation."],
     ["Donations have almost stopped this week.", "The target is three times what the charity raised last year.",
      "Several other campaigns in the town ask for money at the same time."],
     "a campaign like this reached its target"),
    ("A farmer has planted wheat on a large field this year.",
     "Will this year's wheat yield be higher than last year's?",
     ["Rainfall has been ideal through the growing season.", "The farmer switched to a higher-yield variety.",
      "No pests have been seen in the field."],
     ["A long drought hit the region in early summer.", "Hail damaged part of the crop.",
      "Fertiliser was too expensive to apply as usual."],
     "the yield was higher than the year before"),
    ("A popular band has announced a single concert in a mid-sized city.",
     "Will the concert sell out?",
     ["The band's last tour sold out in minutes.", "Fans queued overnight for presale tickets.",
      "The venue is smaller than usual for this band."],
     ["Tickets are priced much higher than on past tours.", "A rival festival takes place the same weekend.",
      "Only a fifth of the tickets sold in the first week."],
     "a concert like this sold out"),
    ("A school is trying a new reading programme with its youngest pupils.",
     "Will the pupils' reading scores improve by the end of the year?",
     ["Teachers were fully trained before the start.", "Pupils read for an extra half hour each day.",
      "Similar schools saw big gains with the same programme."],
     ["Many pupils have missed school this year.", "The programme started late, in the spring term.",
      "Teachers say the materials are confusing."],
     "scores improved by the end of the year"),
    ("A research team is trying to repeat a well-known laboratory experiment.",
     "Will the team get the same result as the original study?",
     ["The original result has been repeated by three other labs.", "The team is using the original equipment.",
      "Their pilot run matched the original closely."],
     ["The original study was very small.", "Two earlier attempts by other labs failed.",
      "The team had to change the procedure in a key step."],
     "a repeat attempt like this got the same result"),
    ("A ferry crosses a narrow strait several times a day.",
     "Will tomorrow's first crossing be cancelled?",
     ["Gale-force winds are forecast overnight.", "The ferry operator warned of possible disruption.",
      "The ferry's engine was repaired only yesterday."],
     ["The sea has been calm all week.", "A second ferry is on standby.",
      "Tomorrow's forecast is light winds."],
     "the first crossing was cancelled"),
    ("A family dog, Bruno, went missing in the woods near home yesterday afternoon.",
     "Will Bruno come home by himself within three days?",
     ["Bruno has found his way home before.", "The woods are small and border the family's garden.",
      "Neighbours saw him near the house this morning."],
     ["Bruno is a young dog new to the area.", "A busy road runs between the woods and the house.",
      "Heavy snow has covered all tracks."],
     "a dog in this situation came home by itself"),
    ("A shop has started selling a new brand of sparkling water.",
     "Will the new brand become one of the shop's three best-sellers within a month?",
     ["It is cheaper than all the other brands.", "The shop gave it the best shelf space.",
      "Customers asked for it before it arrived."],
     ["It costs more than the market leader.", "The shop only stocks it in one small bottle size.",
      "A taste test rated it below the other brands."],
     "a new brand like this became a top-three seller"),
    ("A town plans to hold its annual marathon in early October.",
     "Will more than five thousand runners finish the race?",
     ["Registrations are already over seven thousand.", "The course was made flatter this year.",
      "Cool, dry weather is forecast for race day."],
     ["The race clashes with a major marathon in a nearby city.", "Entry fees were raised by half.",
      "A heatwave is forecast for race day."],
     "more than five thousand runners finished"),
    ("An old bridge in the town is being inspected before winter.",
     "Will the inspectors close the bridge to heavy vehicles?",
     ["Cracks were reported in two of its supports.", "The bridge has not been repaired in thirty years.",
      "Heavy lorries use it every hour."],
     ["The bridge was strengthened last year.", "The previous inspection found no problems.",
      "Heavy traffic already uses a new bypass."],
     "the inspectors closed a bridge like this to heavy vehicles"),
]

NEUTRAL = ["It is a weekday in late spring.", "Several people have been talking about it.",
           "Nothing unusual has happened in the area recently.", "The question came up during a conversation.",
           "Most details are already known to everyone involved."]
RATES = [3, 6, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 95]


def background(prop, rng):
    intro, _, pro, con, rate_phrase = prop
    if rng.random() < 0.5:
        r = rng.choice(RATES)
        lines = [f"In similar situations in the past, {rate_phrase} about {r} times in 100."]
        lines += rng.sample(NEUTRAL, 1)
        truth = rng.random() < r / 100
        meta = {"kind": "rate", "rate": r}
    else:
        kp, kc = rng.choice([0, 1, 1, 2, 2, 3]), rng.choice([0, 1, 1, 2, 2, 3])
        lines = rng.sample(pro, kp) + rng.sample(con, kc) + rng.sample(NEUTRAL, 1)
        rng.shuffle(lines)
        truth = rng.random() < 1 / (1 + math.exp(-1.2 * (kp - kc)))
        meta = {"kind": "cues", "pro": kp, "con": kc}
    return intro + " " + " ".join(lines), truth, meta


def prompt(bg, ev, question):
    """ev None = no evidence block at all (the 'omit' start, the cleanest one in general_start_check)."""
    info = "" if ev is None else f"\n\nNew information:\n{ev}"
    return f"{SETTING}\n\nBackground:\n{bg}{info}\n\n{question}\n\nAnswer Yes or No only."


def build(per_prop, seed, start="pending"):
    rng, items = random.Random(seed), []
    for j, prop in enumerate(PROPS):
        for k in range(per_prop):
            bg, truth, meta = background(prop, rng)
            q = prop[1]
            tests = {t: {"target_name": "yes", "B": prompt(bg, PENDING if start == "pending" else None, q),
                         "pairs": {w: {"P": prompt(bg, p, q), "N": prompt(bg, n, q)} for w, (p, n) in ws.items()}}
                     for t, ws in EVIDENCE.items()}
            items.append({"hadm_id": 930000 + j * 100 + k, "true_disease": "yes" if truth else "no",
                          "secondary_dzs": [], "domain": "general", "proposition": j, "history": bg,
                          "background": meta, "tests": tests})
    return items


def split(items, seed):
    """Half of each proposition's backgrounds to practice, half to test (fixed seed)."""
    rng, prac, test = random.Random(seed), [], []
    for j in sorted({it["proposition"] for it in items}):
        cs = [it for it in items if it["proposition"] == j]
        rng.shuffle(cs)
        prac += cs[:len(cs) // 2]
        test += cs[len(cs) // 2:]
    return sorted(prac, key=lambda it: it["hadm_id"]), sorted(test, key=lambda it: it["hadm_id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-prop", type=int, default=10, help="backgrounds per proposition")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    ap.add_argument("--start", default="pending", choices=["pending", "omit"],
                    help="omit: B prompts carry no evidence block (files general_omit_*.jsonl)")
    a = ap.parse_args()
    items = build(a.per_prop, a.seed, a.start)
    stem = "general" if a.start == "pending" else "general_omit"
    prac, test = split(items, a.seed)
    for tag, rows in (("pool", items), ("practice", prac), ("test", test)):
        p = Path(a.out) / f"{stem}_{tag}.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{p}: {len(rows)} cases")
    print(f"true answer yes: {sum(it['true_disease'] == 'yes' for it in items)} / {len(items)}")


if __name__ == "__main__":
    main()
