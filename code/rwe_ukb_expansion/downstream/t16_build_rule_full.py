#!/usr/bin/env python3
"""The counter-rule idea of t15_build_rule.py at the size of the MAIN model (2026-12-03).
Control: data/sft_joint.json (9,592 comparison questions of both cohorts; the training set of sft_s0 / sft_s1). Among its 1,232 directional UK Biobank one-entity
questions 11.7% have an answer that goes against the entity-blind target rule (d23_direction.py, section B2).
Arms (same 9,592 rows except for swaps inside the UK Biobank one-entity part; every family keeps its number of rows, the 'no clear difference' questions, the two-entity
questions and all MIMIC questions are untouched):
  sftj_RX   every counter-rule question that the training entities supply is put in; the same number of rule-right questions of the same family is taken out
  sftj_RD   as sftj_RX, then counter-rule questions are repeated (at most 3 copies of a question) until they are half of the family's directional questions, again in
            exchange for rule-right questions
Verified answers; no patient data.
Usage: python t16_build_rule_full.py  ->  train/sftj_RX.json, train/sftj_RD.json (manifest.json is extended)"""
import json, sys, random, collections
import numpy as np
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; OUT = B + "downstream/train/"
sys.path.insert(0, D + "kgx"); import kgenv as K
def row(q, copy=0): return dict(id=f"ukb|within|{q['qid']}" + (f"#copy{copy}" if copy else ""), cohort="ukb", qid=q["qid"], family=q["fam"], form="within", gold=q["gold"], source_split="train", messages=K.prompt(q, "none") + [{"role": "assistant", "content": "ABC"[q["gold"]]}])
QW = K.questions("within", "train"); BYQ = {q["qid"]: q for q in QW}; T2 = json.load(open(D + "out/rl/table2.json")); _t = collections.defaultdict(list)
for p, v in T2.items():
    if v["split"] == "train":
        for c in v["cands"]: _t[(c["fam"], c["target"])].append(abs(c["d"]))
TYP = {k: float(np.median(v)) for k, v in _t.items()}
def kind(q):
    x, y = TYP.get((q["fam"], q["a"])), TYP.get((q["fam"], q["b"]))
    return "none" if q["gold"] == 2 or x is None or y is None or x == y else ("right" if (0 if x > y else 1) == q["gold"] else "wrong")
CTL = json.load(open(B + "data/sft_joint.json")); man = json.load(open(OUT + "manifest.json")); FAMS = sorted({q["fam"] for q in QW})
isw = lambda r: r["cohort"] == "ukb" and r["form"] == "within"
def share(rows):
    c = collections.Counter(kind(BYQ[r["qid"]]) for r in rows if isw(r)); return c, 100 * c["wrong"] / (c["wrong"] + c["right"])
def build(name, copies):
    rnd = random.Random("rule-full|" + name); rows = list(CTL); log = []
    for f in FAMS:
        idx = {k: [i for i, r in enumerate(rows) if isw(r) and r["family"] == f and kind(BYQ[r["qid"]]) == k] for k in ("right", "wrong")}; have = {rows[i]["qid"] for i in idx["wrong"]}; nd = len(idx["right"]) + len(idx["wrong"])
        uniq = [q for q in QW if q["fam"] == f and kind(q) == "wrong"]; new = [q for q in uniq if q["qid"] not in have]; rnd.shuffle(new); add = [row(q) for q in new]
        if copies > 1:
            target = min(nd // 2, copies * len(uniq)); pool = [(q, c) for c in range(1, copies) for q in rnd.sample(uniq, len(uniq))]; add += [row(q, c) for q, c in pool[:max(0, target - len(have) - len(add))]]
        out = list(idx["right"]); rnd.shuffle(out); add = add[:len(out)]
        for i, r in zip(out, add): rows[i] = r
        log.append(f"{f} {len(idx['wrong'])}->{len(idx['wrong']) + len(add)} of {nd}")
    assert len(rows) == len(CTL) == len({r["id"] for r in rows}) and collections.Counter((r["cohort"], r["form"], r["family"]) for r in rows) == collections.Counter((r["cohort"], r["form"], r["family"]) for r in CTL)
    assert all(a is b for a, b in zip(rows, CTL) if not isw(b) or kind(BYQ[b["qid"]]) != "right") and all(r["source_split"] == "train" for r in rows)
    c, s = share(rows); ndup = sum("#copy" in r["id"] for r in rows); json.dump(rows, open(OUT + name + ".json", "w"))
    man[name] = dict(n=len(rows), note=f"sft_joint with the UK Biobank one-entity part rebalanced: counter-rule share of its directional questions {s:.1f}% ({ndup} repeated rows)", by=dict(collections.Counter(f"{r['cohort']}:{r['form']}:{r['family']}" for r in rows)))
    print(f"{name:8s} {len(rows)} rows | UKB one-entity: no-difference {c['none']}, rule right {c['right']}, counter-rule {c['wrong']} ({s:.1f}% of directional), repeated rows {ndup} | changed rows {sum(a is not b for a, b in zip(rows, CTL))}\n         counter-rule by family: " + "; ".join(log))
c, s = share(CTL); print(f"control  {len(CTL)} rows | UKB one-entity: no-difference {c['none']}, rule right {c['right']}, counter-rule {c['wrong']} ({s:.1f}% of directional)")
build("sftj_RX", 1); build("sftj_RD", 3); json.dump(man, open(OUT + "manifest.json", "w"), indent=1)
