#!/usr/bin/env python3
"""Deeper questions, step 2 — effect-modification questions with answers verified in the held-out regions. No data access (reads the subgroup grid and the judge's caches).

One question: an entity, one of its clear effects on a target, and two disjoint groups of people -> "in which group is this effect stronger?"  Options: group 1, group 2, no clear difference (order of the two groups is random).
Gold = the judge's rule on the population contrast (dv_spec.verdict over H1 and H2: the effect must be clear overall; a difference between the groups counts when it is at least the margin, |z| >= 3.5 pooled and of the same sign in both regions;
'no clear difference' only when the difference is tightly bounded inside the margin). Undecided contrasts are dropped and counted.
Splits follow the entities (same as the other question sets). Training questions never name an evaluation entity; evaluation questions never have a training entity as the target.
2026-12-04 SUB_SET=v2: the eight further modifiers of s10 (out/subgroup_v2/); the first-named group of each pair is the higher-risk one, as before.
Usage: [SUB_SET=v2] python subgroup/s20_questions.py  ->  out/subgroup[_v2]/questions.json, make_up.json"""
import sys, os, json, random, hashlib, collections
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import dv_spec as S
V2 = os.environ.get("SUB_SET") == "v2"; OUT = ROOT + ("/out/subgroup_v2/" if V2 else "/out/subgroup/"); RL = ROOT + "/out/rl/"; JDIR = ROOT + "/out/judge/"
G = json.load(open(OUT + "grid.json")); T2 = json.load(open(RL + "table2.json")); GENE = json.load(open(RL + "gene.json")); train = {p for p in T2 if T2[p]["split"] == "train"}; evalu = {p for p in T2 if T2[p]["split"] != "train"}
GROUP = {"sex": ("men", "women"), "age": ("people aged 60 or older at baseline", "people younger than 60 at baseline"), "smoking": ("current smokers", "people who do not currently smoke"),
         "obesity": ("people with obesity (BMI of 30 or more)", "people without obesity (BMI below 30)"), "diabetes": ("people with diabetes at baseline", "people without diabetes at baseline"),
         "statin": ("people taking a statin at baseline", "people not taking a statin at baseline"), "bpmed": ("people taking blood-pressure medication at baseline", "people not taking blood-pressure medication at baseline"),
         "ascvd": ("people with atherosclerotic cardiovascular disease at baseline", "people without atherosclerotic cardiovascular disease at baseline"),
         "ckd": ("people with chronic kidney disease at baseline", "people without chronic kidney disease at baseline"), "htn": ("people with hypertension on record", "people without hypertension on record"),
         "crp": ("people with hs-CRP of 2 mg/L or more", "people with hs-CRP below 2 mg/L"), "prs": ("people in the top third of a coronary polygenic score", "people in the lower two thirds of that score"),
         "apoe4": ("carriers of the APOE epsilon-4 allele (rs429358)", "non-carriers of the APOE epsilon-4 allele")}
def held(fold, e):
    f = JDIR + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
    if not os.path.exists(f): return None
    x = json.load(open(f))["x"]; return tuple(x) if x else None
def ent(x): return (f"the genetic variant {x['entity']}" + (f" (gene {GENE[x['entity']]})" if GENE.get(x["entity"]) else "")) if x["kind"] == "gene" else (f"the drug class {x['entity']}" if x["kind"] == "drug" else f"the condition {x['entity']}")
def vname(t): return f"{t} (gene {GENE[t]})" if GENE.get(t) else t
TAIL = " In which of the two groups of people below is this effect stronger?"
Q = {"G2B": lambda x, t: f"Effect modification, genetics. Consider {ent(x)} and the baseline biomarker {t}: each extra copy of the counted allele shifts the biomarker (per-allele difference in SD units).",
     "G2D": lambda x, t: f"Effect modification, genetics. Consider {ent(x)} and the condition {t}: each extra copy of the counted allele changes the odds of having the condition (per-allele odds ratio).",
     "C2D": lambda x, t: f"Effect modification, disease course. Compare adults who already had {ent(x)[4:]} at baseline with adults who had not, for a NEW diagnosis of {t} after baseline (age- and sex-standardised rate ratio).",
     "C2B": lambda x, t: f"Effect modification, disease profile. Compare adults with a history of {ent(x)[4:]} with adults without it on the measurement {t} (standardised mean difference; a name ending in _pslope6 is the yearly trend of that measurement in primary care).",
     "B2C": lambda x, t: f"Effect modification, risk factors. Consider new diagnoses of {ent(x)[4:]} after baseline and the baseline biomarker {t} as a predictor (hazard ratio per SD, adjusted for age and sex).",
     "G2C": lambda x, t: f"Effect modification, genetics of a disease. Consider {ent(x)} and the variant {vname(t)} (per-allele odds ratio of the condition).",
     "R2B": lambda x, t: f"Effect modification, drug response. Consider first-time starters of {ent(x)} and the primary-care measurement {t}: its change after the first prescription, relative to matched people who did not start the drug (in SD units)."}
out = []; make = collections.defaultdict(collections.Counter)
for pid in sorted(G):
    x = T2[pid]; split = x["split"]
    for c in G[pid]:
        tp = [p + c["target"] for p in ("C_", "G_", "R_")]
        if split == "train" and any(p in evalu for p in tp): make[c["fam"]]["names an evaluation entity"] += 1; continue
        if split != "train" and any(p in train for p in tp): make[c["fam"]]["target is a training entity"] += 1; continue
        A, B = c["claim"]["A"], c["claim"]["B"]; hs = {f: [held(f, A), held(f, B)] for f in ("H1", "H2")}
        if any(v is None for xs in hs.values() for v in xs): make[c["fam"]]["na"] += 1; continue
        v, d, se = S.verdict(c["claim"], hs); make[c["fam"]]["real" if v in (0, 1) else "none" if v == 2 else str(v)] += 1
        if v not in (0, 1, 2): continue
        n1, n2 = GROUP[c["mod"]]   # first = the higher-risk group (the "A" estimate of the claim)
        ea, eb = S.ivw([hs["H1"][0], hs["H2"][0]])[0], S.ivw([hs["H1"][1], hs["H2"][1]])[0]; flip = random.Random(f"{pid}|{c['fam']}|{c['target']}|{c['mod']}").random() < 0.5
        opts = [n2, n1, "no clear difference"] if flip else [n1, n2, "no clear difference"]; gold = int(v) if v == 2 else (1 - int(v) if flip else int(v))
        out.append(dict(qid=f"{pid}|{c['fam']}|{c['target']}|{c['mod']}", form="sub", pid=pid, kind=x["kind"], cluster=x["cluster"], split=split, fam=c["fam"], target=c["target"], mod=c["mod"], first=1 if flip else 0, question=Q[c["fam"]](x, c["target"]) + TAIL, options=opts, gold=gold,
                        strong=(2 if v == 2 else int(v)), eff=[round(eb, 4), round(ea, 4)] if flip else [round(ea, 4), round(eb, 4)], effD=c["est"]))
json.dump(out, open(OUT + "questions.json", "w")); json.dump({f: dict(c) for f, c in make.items()}, open(OUT + "make_up.json", "w"), indent=1)
print("contrasts by outcome of the judge (real = one group clearly stronger; none = clearly no difference; amb = undecided; weak = the overall effect itself is not clear in the held-out regions; na = not estimable there):")
for f in ("C2D", "C2B", "R2B", "B2C", "G2B", "G2D", "G2C"):
    m = make[f]; n = sum(m[k] for k in ("real", "none", "amb", "weak", "na")); print(f"   {f}: judged {n} | real {m['real']} ({100 * m['real'] / max(1, n):.1f}%) | none {m['none']} ({100 * m['none'] / max(1, n):.1f}%) | undecided {m['amb']} ({100 * m['amb'] / max(1, n):.1f}%) | weak {m['weak']} | na {m['na']} | left out by the strict rule {m['names an evaluation entity'] + m['target is a training entity']}")
print("questions", len(out))
for s in ("train", "val", "test"):
    qs = [q for q in out if q["split"] == s]; print(f"  {s}: {len(qs)} questions, {len({q['pid'] for q in qs})} entities | truth: a group is stronger {sum(q['gold'] != 2 for q in qs)}, no clear difference {sum(q['gold'] == 2 for q in qs)} | by family {dict(collections.Counter(q['fam'] for q in qs))} | by modifier {dict(collections.Counter(q['mod'] for q in qs))}")
st = collections.defaultdict(collections.Counter)
for q in out: st[q["mod"]][("first group", "second group", "no difference")[q["strong"]]] += 1
print("which group is stronger, by modifier (first group = men / 60 or older / current smokers / obesity / diabetes):"); [print("   ", k, dict(v)) for k, v in st.items()]
q = next((q for q in out if q["pid"] == "G_rs429358" and q["target"] == "dementia"), out[0]); print("\n" + q["question"], q["options"], "gold", q["gold"], "effects", q["eff"])
