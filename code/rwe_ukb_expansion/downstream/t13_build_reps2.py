#!/usr/bin/env python3
"""Replicates for the remaining arms of the question-variety figure (one, two and three families; 900 questions), which so far had one draw and one training seed each.
Same construction as t12_build_reps.py (new question draw per replicate; the training seed is set in the job line): 600 within + 1,200 cross questions of the UK Biobank
training entities with the family quota of the arm; N900 = 300 + 600 at the seven-family quotas. Verified answers; no patient data.
Usage: python t13_build_reps2.py  ->  train/<arm>_r1.json, _r2.json (manifest.json is extended)"""
import json, os, sys, random, collections
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; OUT = B + "downstream/train/"
sys.path.insert(0, D + "kgx"); import kgenv as K
def row(q, form): return dict(id=f"ukb|{form}|{q['qid']}", cohort="ukb", qid=q["qid"], family=q["fam"], form=form, gold=q["gold"], source_split="train", messages=K.prompt(q, "none") + [{"role": "assistant", "content": "ABC"[q["gold"]]}])
W = [row(q, "within") for q in K.questions("within", "train")]; X = [row(q, "cross") for q in K.questions("cross", "train")]; man = json.load(open(OUT + "manifest.json"))
Q7 = {"C2D": 500, "C2B": 450, "B2C": 500, "R2B": 150, "G2B": 100, "G2C": 50, "G2D": 50}
def arm(name, quota, nw, nx, like):
    rnd = random.Random("rep|" + name); first = json.load(open(OUT + like + ".json")); fi = {r["id"] for r in first}; comp = collections.Counter((r["form"], r["family"]) for r in first); rows = []      # the composition (form x family) of the first draw is reproduced exactly
    for (form, f), k in sorted(comp.items()): c = [r for r in (W if form == "within" else X) if r["family"] == f]; rnd.shuffle(c); assert len(c) >= k, (f, len(c), k); rows += c[:k]
    assert len({r["id"] for r in rows}) == len(rows) == len(first); random.Random(0).shuffle(rows); json.dump(rows, open(OUT + name + ".json", "w"))
    man[name] = dict(n=len(rows), note=f"replicate draw of {like}: within {nw} cross {nx}; same form x family composition", by=dict(collections.Counter(f"{r['cohort']}:{r['form']}:{r['family']}" for r in rows)))
    print(f"{name:16s} {len(rows):5d} q | shared with the first draw ({like}) {len(fi & {r['id'] for r in rows})} | answers A/B/none {[sum(r['gold'] == k for r in rows) for k in (0, 1, 2)]}")
ARMS = [("K1_C2B", {"C2B": 1}, 600, 1200), ("K1_B2C", {"B2C": 1}, 600, 1200), ("K2_C2D_C2B", {"C2D": 1, "C2B": 1}, 600, 1200), ("K2_C2D_B2C", {"C2D": 1, "B2C": 1}, 600, 1200), ("K2_C2B_B2C", {"C2B": 1, "B2C": 1}, 600, 1200), ("K3_dis", {"C2D": 1, "C2B": 1, "B2C": 1}, 600, 1200), ("N900", Q7, 300, 600)]
for r in (1, 2):
    for a, q, nw, nx in ARMS: arm(f"{a}_r{r}", q, nw, nx, a)
json.dump(man, open(OUT + "manifest.json", "w"), indent=1)
