#!/usr/bin/env python3
"""Does the joint (two-cohort) model's gain on unseen entities depend on the other cohort having trained on the same disease?
Entities were split within each cohort, so a UK Biobank test condition can be a MIMIC training disease (and the other way round). Using the hand-made map of clearly matching
conditions (mimic/m45_concordance.py), every test question is marked 'exposed' when any condition it involves (entity or condition-type target) is matched to a TRAINING disease
of the other cohort. Forced choice (directional truths) is then reported for the untrained model, the single-cohort model (cannot have seen the other cohort) and the joint model,
on exposed and unexposed questions. Reads questions and stored model outputs only. Usage: python x80_cross_cohort_overlap.py -> out/cross_cohort_overlap.json"""
import json, re, ast, collections
import numpy as np
DS = "/path/to/workspace/rwe_ukb_expansion_20261130/downstream/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"
src = open(D + "mimic/m45_concordance.py").read(); MAP = ast.literal_eval(re.search(r"^MAP = (\{.*?\})\s*$", src, re.S | re.M).group(1)); SP = json.load(open(D + "out/mimic/split.json")); T2 = json.load(open(D + "out/rl/table2.json"))
MAP = {u: m for u, m in MAP.items() if m in SP}; REV = collections.defaultdict(set)
for u, m in MAP.items(): REV[m].add(u)
U_SPLIT = {v["entity"]: v["split"] for v in T2.values() if v["kind"] == "cond"}; S = json.load(open(DS + "suite.json"))
def load(a): d = json.load(open(DS + f"out/{a}.json")); return dict(zip(d["ids"], d["s0"]))
def ukb_conds(x):
    m = x["meta"]; c = [T2[p]["entity"] for p in (m.get("pid"), m.get("pid_b")) if p and T2[p]["kind"] == "cond"]
    if m["family"] == "C2D": c += [m[k] for k in ("a", "b", "target") if k in m and m[k] in U_SPLIT or (k in m and m[k] in MAP)]
    return set(c)
def mim_codes(x): m = x["meta"]; return {m[k] for k in ("pid", "pid_b", "a", "b", "target") if k in m}
out = {}; te = sorted(e for e, s in U_SPLIT.items() if s == "test"); mt = sorted(c for c, v in SP.items() if v["split"] == "test")
out["ukb_test_conditions"] = dict(n=len(te), matched_to_mimic=sum(e in MAP for e in te), matched_to_mimic_train=sorted(e for e in te if e in MAP and SP[MAP[e]]["split"] == "train"))
out["mimic_test_diseases"] = dict(n=len(mt), matched_to_ukb=sum(c in REV for c in mt), matched_to_ukb_train=sorted(SP[c]["name"] for c in mt if any(U_SPLIT.get(u) == "train" for u in REV.get(c, ()))))
print("UK Biobank test conditions:", out["ukb_test_conditions"]); print("MIMIC test diseases:", out["mimic_test_diseases"])
SC = {a: load(a) for a in ("base", "ukb_only", "mimic_only", "sft_s0")}
def fc(a, Q): return 100 * np.mean([int(np.argmax(SC[a][x["id"]][:2])) == x["gold"] for x in Q]) if Q else float("nan")
print(f"\n{'forced choice on directional truths (chance 50)':58s}{'n':>6s}{'untrained':>11s}{'own cohort':>12s}{'joint':>8s}{'joint - own':>13s}")
for st, own, expo in (("ukb_test_within", "ukb_only", lambda x: any(e in MAP and SP[MAP[e]]["split"] == "train" for e in ukb_conds(x))), ("ukb_test_cross", "ukb_only", lambda x: any(e in MAP and SP[MAP[e]]["split"] == "train" for e in ukb_conds(x))),
                      ("mimic_test_within", "mimic_only", lambda x: any(U_SPLIT.get(u) == "train" for c in mim_codes(x) for u in REV.get(c, ()))), ("mimic_test_cross", "mimic_only", lambda x: any(U_SPLIT.get(u) == "train" for c in mim_codes(x) for u in REV.get(c, ())))):
    Q = [x for x in S if x["set"] == st and x["gold"] != 2 and all(x["id"] in SC[a] for a in SC)]
    for lab, sub in (("exposed in the other cohort's training", [x for x in Q if expo(x)]), ("not exposed (no matched training disease)", [x for x in Q if not expo(x)])):
        r = dict(n=len(sub), untrained=fc("base", sub), own=fc(own, sub), joint=fc("sft_s0", sub)); out[f"{st}|{lab.split()[0]}"] = r
        print(f"{st:18s} {lab:39s}{r['n']:6d}{r['untrained']:11.1f}{r['own']:12.1f}{r['joint']:8.1f}{r['joint'] - r['own']:+13.1f}")
json.dump(out, open(DS + "out/cross_cohort_overlap.json", "w"), indent=1)
