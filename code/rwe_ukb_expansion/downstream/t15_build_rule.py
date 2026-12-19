#!/usr/bin/env python3
"""Training sets that raise the share of 'counter-rule' questions (2026-12-02).
Background: on one-entity comparisons (one entity, two targets) a rule that ignores the entity - pick the target whose effect is typically larger over the training
entities - scores 85.2 on the UK Biobank test questions, and the trained models do not exceed it (d23_direction.py, section B2). In the usual training draw only about
12% of the directional one-entity questions have an answer that goes AGAINST this rule, so the rule is the cheapest thing to learn.
Arms (1,800 questions each, the seven-family composition of K7_all: 600 one-entity + 1,200 two-entity; the two-entity part and the 'no clear difference' questions of
the one-entity part keep the composition of K7_all, new draw):
  RB_s<k>   rule-balanced: in every family half of the directional one-entity questions are counter-rule, as far as the training entities supply them
  RX_s<k>   counter-rule as far as possible: every available counter-rule question up to the family's number of directional questions
The control is K7_all and its replicates (natural share). Verified answers; no patient data.
Usage: python t15_build_rule.py  ->  train/RB_s0..2.json, RX_s0..2.json (manifest.json is extended; the draws are fixed by the arm name, so earlier files are reproduced)"""
import json, os, sys, random, collections
import numpy as np
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; OUT = B + "downstream/train/"
sys.path.insert(0, D + "kgx"); import kgenv as K
def row(q, form): return dict(id=f"ukb|{form}|{q['qid']}", cohort="ukb", qid=q["qid"], family=q["fam"], form=form, gold=q["gold"], source_split="train", messages=K.prompt(q, "none") + [{"role": "assistant", "content": "ABC"[q["gold"]]}])
QW = K.questions("within", "train"); QX = K.questions("cross", "train"); man = json.load(open(OUT + "manifest.json")); first = json.load(open(OUT + "K7_all.json"))
T2 = json.load(open(D + "out/rl/table2.json")); _t = collections.defaultdict(list)
for p, v in T2.items():
    if v["split"] == "train":
        for c in v["cands"]: _t[(c["fam"], c["target"])].append(abs(c["d"]))
TYP = {k: float(np.median(v)) for k, v in _t.items()}
def kind(q):   # 'none' = true answer no clear difference (or the rule is undecided), 'right' / 'wrong' = the rule agrees / disagrees with the verified answer
    x, y = TYP.get((q["fam"], q["a"])), TYP.get((q["fam"], q["b"]))
    return "none" if q["gold"] == 2 or x is None or y is None or x == y else ("right" if (0 if x > y else 1) == q["gold"] else "wrong")
BYQ = {q["qid"]: q for q in QW}; FIRSTW = collections.Counter((r["family"], kind(BYQ[r["qid"]])) for r in first if r["form"] == "within"); FIRSTX = collections.Counter(r["family"] for r in first if r["form"] == "cross")
FAMS = sorted({q["fam"] for q in QW}); POOL = {(f, k): [q for q in QW if q["fam"] == f and kind(q) == k] for f in FAMS for k in ("none", "right", "wrong")}
def arm(name, mode):
    rnd = random.Random("rule|" + name); rows = []; tally = collections.Counter()
    for f in FAMS:
        nd = FIRSTW[(f, "right")] + FIRSTW[(f, "wrong")]; nw = min(len(POOL[(f, "wrong")]), nd // 2 if mode == "balanced" else nd); take = {"none": FIRSTW[(f, "none")], "wrong": nw, "right": nd - nw}
        for k, n in take.items(): c = list(POOL[(f, k)]); rnd.shuffle(c); assert len(c) >= n, (f, k, len(c), n); rows += [row(q, "within") for q in c[:n]]; tally[k] += n
    for f, n in sorted(FIRSTX.items()): c = [q for q in QX if q["fam"] == f]; rnd.shuffle(c); assert len(c) >= n; rows += [row(q, "cross") for q in c[:n]]
    assert len({r["id"] for r in rows}) == len(rows) == len(first) and collections.Counter((r["form"], r["family"]) for r in rows) == collections.Counter((r["form"], r["family"]) for r in first)
    random.Random(0).shuffle(rows); json.dump(rows, open(OUT + name + ".json", "w")); share = 100 * tally["wrong"] / (tally["wrong"] + tally["right"])
    man[name] = dict(n=len(rows), note=f"K7_all composition; counter-rule share of the directional one-entity questions {share:.1f}% ({mode})", by=dict(collections.Counter(f"{r['cohort']}:{r['form']}:{r['family']}" for r in rows)))
    print(f"{name:8s} {len(rows):5d} q | one-entity part: no-difference {tally['none']}, rule right {tally['right']}, counter-rule {tally['wrong']} ({share:.1f}% of directional) | answers A/B/C {[sum(r['gold'] == k for r in rows) for k in (0, 1, 2)]}")
print(f"K7_all (control): one-entity part no-difference {sum(v for (f, k), v in FIRSTW.items() if k == 'none')}, rule right {sum(v for (f, k), v in FIRSTW.items() if k == 'right')}, counter-rule {sum(v for (f, k), v in FIRSTW.items() if k == 'wrong')}")
for s in (0, 1, 2): arm(f"RB_s{s}", "balanced"); arm(f"RX_s{s}", "max")
json.dump(man, open(OUT + "manifest.json", "w"), indent=1)
