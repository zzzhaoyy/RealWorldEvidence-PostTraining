#!/usr/bin/env python3
"""Replicates for arms that so far had ONE draw and ONE training seed:
  N3600_r1 / _r2   3,600 comparison questions at the seven-family quotas (the right end of the 'number of questions' curve)
  F_WX_r1          1,800 comparison questions, 900 within + 900 cross (the 'comparison questions only' arm of the question-form result)
  F_WXE_r1         600 within + 600 cross (a subset of F_WX_r1) + 600 single-effect questions (a new sample of E_all)
Same construction as t13_build_reps2.py: a new question draw per replicate, the form x family composition of the first draw reproduced exactly; the training seed is set
in the job line. Verified answers; no patient data.
Usage: python t14_build_reps3.py  ->  train/<arm>.json (manifest.json is extended)"""
import json, os, sys, random, collections
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; OUT = B + "downstream/train/"
sys.path.insert(0, D + "kgx"); import kgenv as K
def row(q, form): return dict(id=f"ukb|{form}|{q['qid']}", cohort="ukb", qid=q["qid"], family=q["fam"], form=form, gold=q["gold"], source_split="train", messages=K.prompt(q, "none") + [{"role": "assistant", "content": "ABC"[q["gold"]]}])
W = [row(q, "within") for q in K.questions("within", "train")]; X = [row(q, "cross") for q in K.questions("cross", "train")]; E = json.load(open(OUT + "E_all.json")); man = json.load(open(OUT + "manifest.json"))
POOL = dict(within=W, cross=X, eff=E)
def comp_of(rows): return collections.Counter((r["form"], r["family"]) for r in rows)
def draw(rnd, comp, pool=None):
    rows = []
    for (form, f), k in sorted(comp.items()): c = [r for r in (pool or POOL[form]) if r["family"] == f and r["form"] == form]; rnd.shuffle(c); assert len(c) >= k, (form, f, len(c), k); rows += c[:k]
    return rows
def save(name, rows, like, note):
    first = json.load(open(OUT + like + ".json")); assert len({r["id"] for r in rows}) == len(rows) == len(first) and comp_of(rows) == comp_of(first) and all(r["source_split"] == "train" for r in rows)
    random.Random(0).shuffle(rows); json.dump(rows, open(OUT + name + ".json", "w")); man[name] = dict(n=len(rows), note=note, by=dict(collections.Counter(f"{r['cohort']}:{r['form']}:{r['family']}" for r in rows)))
    print(f"{name:12s} {len(rows):5d} q | shared with the first draw ({like}) {len({r['id'] for r in first} & {r['id'] for r in rows})} | forms {dict(collections.Counter(r['form'] for r in rows))} | answers A/B/C {[sum(r['gold'] == k for r in rows) for k in (0, 1, 2)]}")
for r in (1, 2):
    like = json.load(open(OUT + "N3600.json")); save(f"N3600_r{r}", draw(random.Random(f"rep|N3600_r{r}"), comp_of(like)), "N3600", "replicate draw of N3600: same form x family composition")
like = json.load(open(OUT + "F_WX.json")); fwx = draw(random.Random("rep|F_WX_r1"), comp_of(like)); save("F_WX_r1", list(fwx), "F_WX", "replicate draw of F_WX: same form x family composition")
like = json.load(open(OUT + "F_WXE.json")); c = comp_of(like); rnd = random.Random("rep|F_WXE_r1")
rows = draw(rnd, {k: v for k, v in c.items() if k[0] != "eff"}, pool=fwx) + draw(rnd, {k: v for k, v in c.items() if k[0] == "eff"})
save("F_WXE_r1", rows, "F_WXE", "replicate draw of F_WXE: comparison rows are a subset of F_WX_r1, single-effect rows a new sample of E_all; same form x family composition")
json.dump(man, open(OUT + "manifest.json", "w"), indent=1)
