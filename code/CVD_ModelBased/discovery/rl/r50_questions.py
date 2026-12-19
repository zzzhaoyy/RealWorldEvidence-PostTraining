#!/usr/bin/env python3
"""Judgement task — comparison questions built from the effect grid, with answers verified in the held-out regions. No data access (reads the grid and the judge's caches).

One question: an entity, one family of effects, two targets a and b -> "on which of the two is the effect stronger?"  Options: a, b, no clear difference.
Gold = the judge's rule on the contrast (dv_spec.verdict over H1 and H2: stronger means larger in absolute size, consistent in both regions; 'no clear difference' only when the difference is tightly bounded).
Undecided contrasts and contrasts where neither effect is clear are dropped. The same template is used for every entity, so a model can only do well by knowing (or learning) what real-world data show.
Splits follow the entities (train 93 / val 36 / test 39); evaluation questions never involve a target that is a training entity.
Usage: python rl/r50_questions.py [pairs per entity and family = 40]  ->  out/rl/judge_questions.json"""
import sys, os, json, random, hashlib, collections
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import dv_spec as S
OUT = ROOT + "/out/rl/"; JDIR = ROOT + "/out/judge/"; NP = int(sys.argv[1]) if len(sys.argv) > 1 else 40
G = json.load(open(OUT + "grid.json")); T2 = json.load(open(OUT + "table2.json")); GENE = json.load(open(OUT + "gene.json")); train = {p for p in T2 if T2[p]["split"] == "train"}
def held(fold, e):
    f = JDIR + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
    if not os.path.exists(f): return None
    x = json.load(open(f))["x"]; return tuple(x) if x else None
def ent(x): return (f"the genetic variant {x['entity']}" + (f" (gene {GENE[x['entity']]})" if GENE.get(x["entity"]) else "")) if x["kind"] == "gene" else (f"the drug class {x['entity']}" if x["kind"] == "drug" else f"the condition {x['entity']}")
def vname(t): return f"{t} ({GENE[t]})" if GENE.get(t) else t
Q = {"G2B": lambda x, a, b: (f"Target genetics. Consider {ent(x)}. Each extra copy of its counted allele shifts baseline biomarkers. On which biomarker is the per-allele effect larger in absolute size (in SD units)?", a, b),
     "G2D": lambda x, a, b: (f"Target genetics. Consider {ent(x)}. Each extra copy of its counted allele changes the odds of having a condition. With which condition is the variant tied more strongly (per-allele odds ratio further from 1)?", a, b),
     "C2D": lambda x, a, b: (f"Disease course. Compare adults who already had {ent(x)[4:]} at baseline with adults who had not. For which NEW diagnosis after baseline is the age- and sex-standardised rate ratio further from 1?", a, b),
     "C2B": lambda x, a, b: (f"Disease profile. Compare adults with a history of {ent(x)[4:]} with adults without it. Which measurement differs more between the two groups (standardised mean difference, in absolute size)? A name ending in _pslope6 is the yearly trend of that measurement in primary care.", a, b),
     "B2C": lambda x, a, b: (f"Risk factors. Consider new diagnoses of {ent(x)[4:]} after baseline. Which baseline biomarker predicts it more strongly (hazard ratio per SD further from 1, adjusted for age and sex)?", a, b),
     "G2C": lambda x, a, b: (f"Genetics of a disease. Consider {ent(x)}. Which variant is tied to it more strongly (per-allele odds ratio further from 1)?", vname(a), vname(b)),
     "R2B": lambda x, a, b: (f"Drug response. Consider first-time starters of {ent(x)}. Which primary-care measurement changes more after the first prescription, relative to matched people who did not start it (in SD units, absolute size)?", a, b)}
out = []; drop = collections.Counter()
for pid in sorted(G):
    x = T2[pid]; split = x["split"]; by = collections.defaultdict(list)
    for c in G[pid]:
        if split != "train" and (("C_" + c["target"]) in train or ("G_" + c["target"]) in train): continue
        h1, h2 = held("H1", c["claim"]["E"]), held("H2", c["claim"]["E"])
        if h1 and h2: by[c["fam"]].append((c, h1, h2))
    for fam, cs in sorted(by.items()):
        if len(cs) < 4: continue
        rnd = random.Random(f"{pid}|{fam}"); pairs = [(i, j) for i in range(len(cs)) for j in range(i + 1, len(cs))]; rnd.shuffle(pairs); n = 0
        for i, j in pairs:
            if n >= NP: break
            (a, a1, a2), (b, b1, b2) = cs[i], cs[j]
            if rnd.random() < 0.5: (a, a1, a2), (b, b1, b2) = (b, b1, b2), (a, a1, a2)
            claim = dict(form="contrast", A=a["claim"]["E"], B=b["claim"]["E"]); v, d, se = S.verdict(claim, {"H1": [a1, b1], "H2": [a2, b2]})
            if v not in (0, 1, 2): drop[str(v)] += 1; continue
            text, na, nb = Q[fam](x, a["target"], b["target"]); n += 1
            out.append(dict(qid=f"{pid}|{fam}|{a['target']}|{b['target']}", pid=pid, kind=x["kind"], cluster=x["cluster"], split=split, fam=fam, a=a["target"], b=b["target"], question=text, options=[na, nb, "no clear difference"], gold=int(v),
                            eff=[round(S.ivw([a1, a2])[0], 4), round(S.ivw([b1, b2])[0], 4)]))
json.dump(out, open(OUT + "judge_questions.json", "w"))
print("questions", len(out), "| dropped as undecided:", dict(drop))
for s in ("train", "val", "test"):
    qs = [q for q in out if q["split"] == s]; print(f"  {s}: {len(qs)} questions, {len({q['pid'] for q in qs})} entities | gold a/b/none {dict(collections.Counter(q['gold'] for q in qs))} | by family {dict(collections.Counter(q['fam'] for q in qs))}")
print(out[0]["question"], out[0]["options"], out[0]["gold"])
