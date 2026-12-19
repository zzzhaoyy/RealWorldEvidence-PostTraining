#!/usr/bin/env python3
"""MIMIC-IV, step 8 — do the two cohorts give the same answer to the same question?  No patient data (reads the two effect grids and the judge's caches).
A hand-made map links UK Biobank conditions to MIMIC conditions of the same meaning (only clear matches). For every triple (condition e, later diagnoses a and b) that both cohorts can estimate, the same answer rule is applied
in each cohort (held-out folds H1 + H2) to 'for which new diagnosis is the rate ratio further from 1'. Reported: how often both cohorts decide, and among those how often they agree.
Also the rank correlation of the log rate ratios themselves over all matched (e, t) cells.
Usage: python mimic/m45_concordance.py  ->  out/mimic/concordance.json"""
import sys, os, json, math, hashlib, itertools, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import dv_spec as S
O = ROOT + "/out/mimic/"; G = json.load(open(O + "grid.json")); SP = json.load(open(O + "split.json")); UG = json.load(open(ROOT + "/out/rl/grid.json")); T2 = json.load(open(ROOT + "/out/rl/table2.json")); JD = ROOT + "/out/judge/"; M = S.MARGIN["logratio"]
MAP = {"acute_kidney_injury": "585.1", "alcohol_disorder": "317", "anaemia": "285", "anxiety": "300", "asthma": "495", "atrial_fibrillation": "427.2", "breast_cancer": "174.1", "chronic_kidney_disease": "585.3", "copd": "496", "dementia": "290.1", "depression": "296.2",
       "diverticular_disease": "562", "electrolyte_disorder": "276", "epilepsy": "345", "gallstones": "574", "gi_bleeding": "578", "gout": "274.1", "heart_failure": "428", "hypertension": "401", "hypotension": "458", "hypothyroidism": "244", "ischaemic_heart_disease": "411",
       "lipid_disorder": "272.1", "lung_cancer": "165.1", "mood_disorders": "296", "myocardial_infarction": "411.2", "obesity": "278.1", "osteoarthritis": "740", "pancreatitis": "577", "parkinsons_disease": "332", "peptic_ulcer": "531", "pneumonia": "480", "prostatic_hyperplasia": "600",
       "reflux_disease": "530.1", "rheumatoid_arthritis": "714.1", "sepsis": "38", "thrombocytopenia": "287.3", "type1_diabetes": "250.1", "type2_diabetes": "250.2", "urinary_tract_infection": "591", "kidney_stones": "594", "psoriasis": "696.4", "sleep_apnoea": "327.3", "cellulitis": "681",
       "aortic_aneurysm": "442", "peripheral_artery_disease": "443", "venous_thromboembolism": "452", "pulmonary_embolism": "415.1", "ischaemic_stroke": "433", "migraine": "340", "osteoporosis": "743", "urinary_incontinence": "599.4", "hf": "428", "af": "427.2", "cirrhosis": "571", "pressure_ulcer": "707", "delirium": "290.2"}
MAP = {u: m for u, m in MAP.items() if m in SP}; print("matched conditions present among the MIMIC nodes:", len(MAP), "|", {u: SP[m]["name"] for u, m in list(MAP.items())})
def held(fold, e):
    f = JD + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
    if not os.path.exists(f): return None
    x = json.load(open(f))["x"]; return tuple(x) if x else None
U = collections.defaultdict(dict)      # UK Biobank: entity -> target -> {H1, H2}
for pid, cs in UG.items():
    x = T2[pid]
    if x["kind"] != "cond" or x["entity"] not in MAP: continue
    for c in cs:
        if c["fam"] == "C2D" and c["target"] in MAP:
            h1, h2 = held("H1", c["claim"]["E"]), held("H2", c["claim"]["E"])
            if h1 and h2: U[x["entity"]][c["target"]] = {"H1": h1, "H2": h2}
def judge(ca, cb):
    a = S.ivw([ca["H1"], ca["H2"]]); b = S.ivw([cb["H1"], cb["H2"]]); sa, sb = S.sgn(a[0]), S.sgn(b[0]); ds = [(sa * ca[f][0] - sb * cb[f][0], math.hypot(ca[f][1], cb[f][1])) for f in ("H1", "H2")]; d, s = S.ivw(ds)
    if max(abs(a[0]) / a[1], abs(b[0]) / b[1]) < S.ZCLEAR: return "weak"
    if abs(d) >= M and abs(d) / s >= S.ZMIN and all(S.sgn(x[0]) == S.sgn(d) for x in ds): return 0 if d > 0 else 1
    return 2 if abs(d) + 1.96 * s <= M else "amb"
cells = []; tab = collections.Counter(); ex = []
for e, ts in U.items():
    me = MAP[e]; common = [t for t in ts if MAP[t] != me and SP[MAP[t]]["cluster"] != SP[me]["cluster"] and len(G["CRS"].get(me, {}).get(MAP[t], {})) == 3]
    for t in common: cells.append((S.ivw([ts[t]["H1"], ts[t]["H2"]])[0], S.ivw([G["CRS"][me][MAP[t]]["H1"], G["CRS"][me][MAP[t]]["H2"]])[0]))
    for a, b in itertools.combinations(sorted(common), 2):
        if MAP[a] == MAP[b]: continue
        vu = judge(ts[a], ts[b]); vm = judge(G["CRS"][me][MAP[a]], G["CRS"][me][MAP[b]]); tab[(str(vu), str(vm))] += 1
        if vu in (0, 1) and vm in (0, 1) and vu != vm and len(ex) < 400: ex.append((e, a, b, vu, vm, round(math.exp(S.ivw([ts[a]["H1"], ts[a]["H2"]])[0]), 2), round(math.exp(S.ivw([ts[b]["H1"], ts[b]["H2"]])[0]), 2), round(math.exp(S.ivw([G["CRS"][me][MAP[a]]["H1"], G["CRS"][me][MAP[a]]["H2"]])[0]), 2), round(math.exp(S.ivw([G["CRS"][me][MAP[b]]["H1"], G["CRS"][me][MAP[b]]["H2"]])[0]), 2)))
x = np.array(cells); from scipy.stats import spearmanr
n = sum(tab.values()); both = sum(v for (u, m), v in tab.items() if u in "012" and m in "012"); dirboth = sum(v for (u, m), v in tab.items() if u in "01" and m in "01"); agree = sum(v for (u, m), v in tab.items() if u in "01" and u == m)
print(f"matched (condition, later diagnosis) cells: {len(x)} | Spearman correlation of the log rate ratios between the cohorts: {spearmanr(x[:, 0], x[:, 1])[0]:.3f} | same side of 1: {100 * np.mean((x[:, 0] > 0) == (x[:, 1] > 0)):.1f}% | median ratio UKB {np.exp(np.median(x[:, 0])):.2f}, MIMIC {np.exp(np.median(x[:, 1])):.2f}")
print(f"matched triples: {n} | decided in UK Biobank {sum(v for (u, m), v in tab.items() if u in '012')} | decided in MIMIC {sum(v for (u, m), v in tab.items() if m in '012')} | decided in both {both}")
print(f"both cohorts name a stronger one: {dirboth} | they name the SAME one: {agree} ({100 * agree / max(dirboth, 1):.1f}%) | opposite: {dirboth - agree}"); print("table (UKB verdict, MIMIC verdict):", dict(tab))
print("opposite answers, first examples (condition, a, b, UKB answer, MIMIC answer, UKB ratios a/b, MIMIC ratios a/b):"); [print("  ", r) for r in ex[:12]]
json.dump(dict(matched=len(MAP), cells=len(x), spearman=float(spearmanr(x[:, 0], x[:, 1])[0]), same_side=float(np.mean((x[:, 0] > 0) == (x[:, 1] > 0))), triples=n, decided_both=both, directional_both=dirboth, agree=agree, table={f"{u}|{m}": v for (u, m), v in tab.items()}, opposite_examples=ex), open(O + "concordance.json", "w"), indent=1)
