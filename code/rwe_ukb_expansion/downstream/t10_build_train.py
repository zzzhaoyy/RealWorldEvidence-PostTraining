#!/usr/bin/env python3
"""Training sets for (a) the strongest SFT and (b) the question-diversity ablation. Training entities only; answers verified in the held-out regions / folds. No patient data.
(a) sft_max.json        every training-entity question: UK Biobank within + ALL cross + effect-modification (subgroup) questions, and the MIMIC training questions
(b) diversity arms, UK Biobank only, each exactly N = 1,800 questions, later trained for the same 300 steps:
    question FAMILIES at a fixed mix of forms (600 within + 1,200 cross):
      K1_<f>      one family (C2D disease course / C2B disease profile / B2C risk factors)
      K2_<f>_<g>  two families, half each
      K3_dis      the three disease families, a third each
      K7_all      all seven families (quota C2D 500, C2B 450, B2C 500, R2B 150, G2B 100, G2C 50, G2D 50)
    question FORMS at the K7 family quotas:
      F_W within only | F_X cross only | F_WX half and half | F_WXS a third each of within, cross and effect-modification questions
Usage: python t10_build_train.py  ->  downstream/train/*.json, train/manifest.json"""
import json, os, sys, random, collections
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; OUT = B + "downstream/train/"; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, D + "kgx"); sys.path.insert(0, D + "subgroup"); sys.path.insert(0, D + "mimic"); import kgenv as K, subenv as SUB, menv as E
def row(q, cohort, form, prompt): return dict(id=f"{cohort}|{form}|{q['qid']}", cohort=cohort, qid=q["qid"], family=q["fam"], form=form, gold=q["gold"], source_split="train", messages=prompt + [{"role": "assistant", "content": "ABC"[q["gold"]]}])
W = [row(q, "ukb", "within", K.prompt(q, "none")) for q in K.questions("within", "train")]; X = [row(q, "ukb", "cross", K.prompt(q, "none")) for q in K.questions("cross", "train")]
SB = [row(q, "ukb", "sub", SUB.prompt(q)) for q in SUB.questions("train")]; MM = [row(q, "mimic", q["form"], E.prompt(q)) for q in E.questions("train")]
man = {}
def save(name, rows, note):
    assert len({r["id"] for r in rows}) == len(rows); random.Random(0).shuffle(rows); json.dump(rows, open(OUT + name + ".json", "w"))
    man[name] = dict(n=len(rows), note=note, by=dict(collections.Counter(f"{r['cohort']}:{r['form']}:{r['family']}" for r in rows))); print(f"{name:14s} {len(rows):6d} | forms {dict(collections.Counter(r['form'] for r in rows))} | families {dict(collections.Counter(r['family'] for r in rows if r['cohort'] == 'ukb'))}")
save("sft_max", W + X + SB + MM, "all training-entity questions of both cohorts incl. effect modification")
def take(pool, fam, n, rnd): c = [r for r in pool if r["family"] == fam]; rnd.shuffle(c); assert len(c) >= n, (fam, len(c), n); return c[:n]
def arm(name, quota, nw, nx, ns=0):
    """quota: {family: share}; nw / nx / ns questions of the within / cross / effect-modification form"""
    rnd = random.Random("div|" + name); tot = sum(quota.values()); rows = []
    for pool, n in ((W, nw), (X, nx)):
        if not n: continue
        qs = {f: int(round(n * s / tot)) for f, s in quota.items()}; f0 = max(qs, key=qs.get); qs[f0] += n - sum(qs.values())
        for f, k in qs.items(): rows += take(pool, f, k, rnd)
    if ns: c = list(SB); rnd.shuffle(c); rows += c[:ns]
    save(name, rows, f"within {nw} cross {nx} sub {ns}; family quota {quota}")
DIS = ["C2D", "C2B", "B2C"]; Q7 = {"C2D": 500, "C2B": 450, "B2C": 500, "R2B": 150, "G2B": 100, "G2C": 50, "G2D": 50}
for f in DIS: arm(f"K1_{f}", {f: 1}, 600, 1200)
for i in range(3):
    for j in range(i + 1, 3): arm(f"K2_{DIS[i]}_{DIS[j]}", {DIS[i]: 1, DIS[j]: 1}, 600, 1200)
arm("K3_dis", {f: 1 for f in DIS}, 600, 1200); arm("K7_all", Q7, 600, 1200)
arm("F_W", Q7, 1800, 0); arm("F_X", Q7, 0, 1800); arm("F_WX", Q7, 900, 900); arm("F_WXS", Q7, 600, 600, 600)
json.dump(man, open(OUT + "manifest.json", "w"), indent=1)
