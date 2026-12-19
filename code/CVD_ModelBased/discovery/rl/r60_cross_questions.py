#!/usr/bin/env python3
"""Judgement task, entity-versus-entity version — the target is FIXED and the two options are two ENTITIES ("which of the two conditions shifts LDL more?").
A statistic about targets cannot answer these (both options share the target), so accuracy above the commonest answer needs knowledge about the entities themselves.
Gold = the judge's rule on the contrast over H1 and H2, as in r50. Both entities of a question come from the same split; training questions never name an evaluation entity (not even as the target),
evaluation questions never use a target that is a training entity. No data access (reads the grid and the judge's caches).
Usage: python rl/r60_cross_questions.py  ->  out/rl/judge_questions_x.json"""
import sys, os, json, random, hashlib, collections
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import dv_spec as S
OUT = ROOT + "/out/rl/"; JDIR = ROOT + "/out/judge/"; CAP = dict(train=9000, val=3000, test=4000)
G = json.load(open(OUT + "grid.json")); T2 = json.load(open(OUT + "table2.json")); GENE = json.load(open(OUT + "gene.json"))
def held(fold, e):
    f = JDIR + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
    if not os.path.exists(f): return None
    x = json.load(open(f))["x"]; return tuple(x) if x else None
def ename(x): return (f"{x['entity']} ({GENE[x['entity']]})" if GENE.get(x["entity"]) else x["entity"])
def vname(t): return f"{t} (gene {GENE[t]})" if GENE.get(t) else t
Q = {"G2B": lambda t: f"Target genetics. Consider the baseline biomarker {t}. For which of the two genetic variants is the per-allele effect on it larger in absolute size (in SD units)?",
     "G2D": lambda t: f"Target genetics. Consider the condition {t}. Which of the two genetic variants is tied to it more strongly (per-allele odds ratio further from 1)?",
     "C2D": lambda t: f"Disease course. Consider NEW diagnoses of {t} after baseline. For which of the two pre-existing conditions is the age- and sex-standardised rate ratio (adults who had the condition at baseline versus adults who had not) further from 1?",
     "C2B": lambda t: f"Disease profile. Consider the measurement {t}. For which of the two conditions does a history of the condition go with a larger standardised mean difference in this measurement (absolute size)? A name ending in _pslope6 is the yearly trend of that measurement in primary care.",
     "B2C": lambda t: f"Risk factors. Consider the baseline biomarker {t}. Which of the two conditions does it predict more strongly as a new diagnosis after baseline (hazard ratio per SD further from 1, adjusted for age and sex)?",
     "G2C": lambda t: f"Genetics of a disease. Consider the genetic variant {vname(t)}. With which of the two conditions is it tied more strongly (per-allele odds ratio further from 1)?",
     "R2B": lambda t: f"Drug response. Consider the primary-care measurement {t}. After the first prescription of which of the two drug classes does it change more, relative to matched people who did not start the drug (in SD units, absolute size)?"}
idx = collections.defaultdict(list); skipped = collections.Counter()
for pid in sorted(G):
    x = T2[pid]; split = x["split"]
    for c in G[pid]:
        own = [p for p in ("C_" + c["target"], "G_" + c["target"], "R_" + c["target"]) if p in T2]
        if split == "train" and any(T2[p]["split"] != "train" for p in own): skipped["training question would name an evaluation entity"] += 1; continue
        if split != "train" and any(T2[p]["split"] == "train" for p in own): skipped["evaluation target is a training entity"] += 1; continue
        h1, h2 = held("H1", c["claim"]["E"]), held("H2", c["claim"]["E"])
        if h1 and h2: idx[(split, c["fam"], c["target"])].append((pid, c, h1, h2))
out = []; drop = collections.Counter()
for (split, fam, tgt), L in sorted(idx.items()):
    if len(L) < 2: continue
    rnd = random.Random(f"{split}|{fam}|{tgt}"); pairs = [(i, j) for i in range(len(L)) for j in range(i + 1, len(L))]; rnd.shuffle(pairs)
    for i, j in pairs[:400]:
        (pa, a, a1, a2), (pb, b, b1, b2) = L[i], L[j]
        if rnd.random() < 0.5: (pa, a, a1, a2), (pb, b, b1, b2) = (pb, b, b1, b2), (pa, a, a1, a2)
        v, d, se = S.verdict(dict(form="contrast", A=a["claim"]["E"], B=b["claim"]["E"]), {"H1": [a1, b1], "H2": [a2, b2]})
        if v not in (0, 1, 2): drop[str(v)] += 1; continue
        xa, xb = T2[pa], T2[pb]
        out.append(dict(qid=f"X|{fam}|{tgt}|{pa}|{pb}", pid=pa, pid_b=pb, kind=xa["kind"], cluster=xa["cluster"], cluster_b=xb["cluster"], split=split, fam=fam, target=tgt, a=xa["entity"], b=xb["entity"], question=Q[fam](tgt), options=[ename(xa), ename(xb), "no clear difference"], gold=int(v),
                        eff=[round(S.ivw([a1, a2])[0], 4), round(S.ivw([b1, b2])[0], 4)]))
# cap every split, keeping families and targets balanced: round-robin over (family, target)
final = []
for s in ("train", "val", "test"):
    by = collections.defaultdict(list)
    for q in out:
        if q["split"] == s: by[(q["fam"], q["target"])].append(q)
    keys = sorted(by); n = 0; k = 0
    while n < CAP[s] and any(by[key] for key in keys):
        key = keys[k % len(keys)]; k += 1
        if by[key]: final.append(by[key].pop(0)); n += 1
json.dump(final, open(OUT + "judge_questions_x.json", "w")); print("decided", len(out), "| kept", len(final), "| undecided dropped:", dict(drop), "| skipped candidates:", dict(skipped))
for s in ("train", "val", "test"):
    qs = [q for q in final if q["split"] == s]; ents = {q["pid"] for q in qs} | {q["pid_b"] for q in qs}
    print(f"  {s}: {len(qs)} questions, {len(ents)} entities, {len({(q['fam'], q['target']) for q in qs})} (family, target) | gold a/b/none {dict(collections.Counter(q['gold'] for q in qs))} | same-cluster pairs {sum(q['cluster'] == q['cluster_b'] for q in qs)} | by family {dict(collections.Counter(q['fam'] for q in qs))}")
tr_e = {q["pid"] for q in final if q["split"] == "train"} | {q["pid_b"] for q in final if q["split"] == "train"}; tr_t = {q["target"] for q in final if q["split"] == "train"}
for s in ("val", "test"):
    qs = [q for q in final if q["split"] == s]; print(f"  {s}: entities also in training {len(({q['pid'] for q in qs} | {q['pid_b'] for q in qs}) & tr_e)}; evaluation entity names appearing as a training target {len({T2[q['pid']]['entity'] for q in qs} & tr_t) + len({T2[q['pid_b']]['entity'] for q in qs} & tr_t)}; questions whose target was a target in training {sum(q['target'] in tr_t for q in qs)}")
q = final[0]; print(q["question"], q["options"], q["gold"], q["eff"])
