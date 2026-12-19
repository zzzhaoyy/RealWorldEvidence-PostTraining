#!/usr/bin/env python3
"""More arms for the question-diversity ablation (UK Biobank training entities only; verified answers; no patient data). All are trained for the same 300 steps as the first twelve.
  volume against variety:   K1_C2D_big  every disease-course question (about 5,000; 2.8 times the budget of the other arms, ONE family)
                            K1_B2C_big  every risk-factor question (about 3,800, ONE family)
  number of ENTITIES at the usual budget (1,800 questions, all seven families at the K7 quotas where the entities allow):
                            E15  questions drawn from 15 training entities (10 conditions, 3 drug classes, 2 variants)
                            E40  from 40 training entities (26 conditions, 10 drug classes, 4 variants);  K7_all = all 93 training entities
Usage: python t11_build_more.py  ->  downstream/train/*.json (manifest.json is extended)"""
import json, os, sys, random, collections
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; OUT = B + "downstream/train/"
sys.path.insert(0, D + "kgx"); import kgenv as K
def row(q, form): return dict(id=f"ukb|{form}|{q['qid']}", cohort="ukb", qid=q["qid"], family=q["fam"], form=form, gold=q["gold"], source_split="train", pid=q["pid"], pid_b=q.get("pid_b"), messages=K.prompt(q, "none") + [{"role": "assistant", "content": "ABC"[q["gold"]]}])
W = [row(q, "within") for q in K.questions("within", "train")]; X = [row(q, "cross") for q in K.questions("cross", "train")]; man = json.load(open(OUT + "manifest.json"))
def save(name, rows, note):
    assert len({r["id"] for r in rows}) == len(rows); random.Random(0).shuffle(rows); json.dump(rows, open(OUT + name + ".json", "w")); ents = {r["pid"] for r in rows} | {r["pid_b"] for r in rows if r["pid_b"]}
    man[name] = dict(n=len(rows), note=note, entities=len(ents), by=dict(collections.Counter(f"{r['cohort']}:{r['form']}:{r['family']}" for r in rows)))
    print(f"{name:12s} {len(rows):5d} q | entities {len(ents):3d} | forms {dict(collections.Counter(r['form'] for r in rows))} | families {dict(collections.Counter(r['family'] for r in rows))}")
for f in ("C2D", "B2C"): save(f"K1_{f}_big", [r for r in W + X if r["family"] == f], f"every {f} question of the training entities")
T2 = K.T2; tr = sorted(p for p in T2 if T2[p]["split"] == "train"); by_kind = collections.defaultdict(list)
for p in tr: by_kind[T2[p]["kind"]].append(p)
Q7 = {"C2D": 500, "C2B": 450, "B2C": 500, "R2B": 150, "G2B": 100, "G2C": 50, "G2D": 50}
def entity_arm(name, nc, nd, ng):
    rnd = random.Random("ent|" + name); sub = set(rnd.sample(by_kind["cond"], nc) + rnd.sample(by_kind["drug"], nd) + rnd.sample(by_kind["gene"], ng))
    w = [r for r in W if r["pid"] in sub]; x = [r for r in X if r["pid"] in sub and r["pid_b"] in sub]; rows = []; short = 0
    for f, q in Q7.items():
        wf = [r for r in w if r["family"] == f]; xf = [r for r in x if r["family"] == f]; rnd.shuffle(wf); rnd.shuffle(xf); nw = min(len(wf), q // 3); nx = min(len(xf), q - nw); nw = min(len(wf), q - nx); rows += wf[:nw] + xf[:nx]; short += q - nw - nx
    if short:                                   # fill what the small entity set cannot supply from its remaining questions, any family
        used = {r["id"] for r in rows}; rest = [r for r in w + x if r["id"] not in used]; rnd.shuffle(rest); rows += rest[:short]
    save(name, rows, f"{nc} conditions, {nd} drug classes, {ng} variants; K7 quotas where available, {short} filled from other families")
entity_arm("E15", 10, 3, 2); entity_arm("E40", 26, 10, 4)
print("K7_all entities:", len({r["pid"] for r in json.load(open(OUT + "K7_all.json")) for _ in [0]} if False else {q["qid"].split("|")[0] for q in json.load(open(OUT + "K7_all.json")) if q["form"] == "within"}), "(within anchors)")
json.dump(man, open(OUT + "manifest.json", "w"), indent=1)
