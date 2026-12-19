#!/usr/bin/env python3
"""Replicates for the main contrast of the question-diversity ablation (variety against volume). The first runs were one draw of questions and one training seed each, and two
near-identical arms (E93s, N900) differed by 3 points on the UK Biobank test and 10 on MIMIC, so the main contrast is repeated with new question draws AND new training seeds.
  K7_all_r1 / _r2   1,800 questions, all seven families at the K7 quotas (600 within + 1,200 cross)       new draw
  K1_C2D_r1 / _r2   1,800 questions, the disease-course family only                                       new draw
  N450_r1 / _r2     450 questions, all seven families                                                     new draw
  (K1_C2D_big has every C2D question, so only its training seed can change; it is re-trained with --seed 1 from the same file.)
UK Biobank training entities only; verified answers; no patient data. Usage: python t12_build_reps.py  ->  train/*.json (manifest.json is extended)"""
import json, os, sys, random, collections
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; OUT = B + "downstream/train/"
sys.path.insert(0, D + "kgx"); import kgenv as K
def row(q, form): return dict(id=f"ukb|{form}|{q['qid']}", cohort="ukb", qid=q["qid"], family=q["fam"], form=form, gold=q["gold"], source_split="train", messages=K.prompt(q, "none") + [{"role": "assistant", "content": "ABC"[q["gold"]]}])
W = [row(q, "within") for q in K.questions("within", "train")]; X = [row(q, "cross") for q in K.questions("cross", "train")]; man = json.load(open(OUT + "manifest.json"))
Q7 = {"C2D": 500, "C2B": 450, "B2C": 500, "R2B": 150, "G2B": 100, "G2C": 50, "G2D": 50}
def arm(name, quota, nw, nx, like):
    rnd = random.Random("rep|" + name); tot = sum(quota.values()); rows = []
    for pool, n in ((W, nw), (X, nx)):
        qs = {f: int(round(n * s / tot)) for f, s in quota.items()}; f0 = max(qs, key=qs.get); qs[f0] += n - sum(qs.values())
        for f, k in qs.items(): c = [r for r in pool if r["family"] == f]; rnd.shuffle(c); assert len(c) >= k, (f, len(c), k); rows += c[:k]
    assert len({r["id"] for r in rows}) == len(rows); random.Random(0).shuffle(rows); json.dump(rows, open(OUT + name + ".json", "w")); first = {r["id"] for r in json.load(open(OUT + like + ".json"))}
    man[name] = dict(n=len(rows), note=f"replicate draw of {like}: within {nw} cross {nx}; family quota {quota}", by=dict(collections.Counter(f"{r['cohort']}:{r['form']}:{r['family']}" for r in rows)))
    print(f"{name:12s} {len(rows):5d} q | shared with the first draw ({like}) {len(first & {r['id'] for r in rows})} | answers A/B/none {[sum(r['gold'] == k for r in rows) for k in (0, 1, 2)]} | families {dict(collections.Counter(r['family'] for r in rows))}")
for r in (1, 2): arm(f"K7_all_r{r}", Q7, 600, 1200, "K7_all"); arm(f"K1_C2D_r{r}", {"C2D": 1}, 600, 1200, "K1_C2D"); arm(f"N450_r{r}", Q7, 150, 300, "N450")
json.dump(man, open(OUT + "manifest.json", "w"), indent=1)
