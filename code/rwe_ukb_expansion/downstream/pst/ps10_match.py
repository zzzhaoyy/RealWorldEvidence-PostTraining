#!/usr/bin/env python3
"""Cohort-specific evidence, step 1 (2026-12-08; review memo 2.5 'population-specific transfer'): the same disease-course comparison answered by two cohorts.
UK Biobank family C2D ('compare adults who already had condition X with adults who had not: for which NEW diagnosis, A or B, is the rate ratio further from 1?', and the
two-entity form 'for which of two prior conditions is the rate ratio for Y further from 1?') has a public counterpart in FinnGen R10 (Risteys endpoint-to-endpoint Cox
results, whole follow-up; files of e30_finngen_fetch.py). Conditions are matched by the hand-written table MAP (clear matches only; fixed on 2026-12-08 before any
matched comparison was computed). For every UK Biobank C2D comparison (all splits) whose condition and targets are all matched, the FinnGen verdict is computed with the
UK Biobank rule without the replication step (clear association |z| >= 4 in one of the two; direction: difference of |log HR| at least log 1.2 with |z| >= 3.5;
'none': difference and 95% interval inside the margin; otherwise undetermined).
Output: pst/matched.json (one row per UK Biobank question: qid, split, form, UK Biobank gold, FinnGen verdict, both estimates), pst/match_info.json (counts).
Question text and aggregates only. Usage: python pst/ps10_match.py"""
import csv, glob, json, math, os, collections
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; E = H + "ext/finngen_r10/"
MAP = {"acute_kidney_injury": "N14_ACUTERENFAIL", "angina": "I9_ANGINA", "anxiety": "F5_ALLANXIOUS", "aortic_aneurysm": "I9_AORTANEUR", "asthma": "J10_ASTHMA", "atrial_fibrillation": "I9_AF", "af": "I9_AF",
       "carpal_tunnel": "G6_CARPTU", "cellulitis": "L12_CELLULITIS", "chronic_kidney_disease": "N14_CHRONKIDNEYDIS", "colorectal_cancer": "C3_COLORECTAL", "conduction_disorder": "I9_CONDUCTIO",
       "copd": "J10_COPD", "dementia": "F5_DEMENTIA", "depression": "F5_DEPRESSIO", "diabetic_eye_disease": "E4_DM2OPTH", "diverticular_disease": "K11_DIVERTIC", "electrolyte_disorder": "E4_FLUIDELECTRO",
       "epilepsy": "G6_EPLEPSY", "gallstones": "K11_CHOLELITH", "glaucoma": "H7_GLAUCOMA", "gout": "M13_GOUT", "hearing_loss": "H8_HL_SEN_NAS", "heart_failure": "I9_HEARTFAIL", "hf": "I9_HEARTFAIL",
       "hypertension": "I9_HYPTENS", "hypotension": "I9_HYPOTE", "hypothyroidism": "E4_HYTHYNAS", "inguinal_hernia": "K11_HERING", "ischaemic_heart_disease": "I9_IHD", "kidney_stones": "N14_CALCUKIDUR",
       "lipid_disorder": "E4_LIPOPROT", "lung_cancer": "C3_BRONCHUS_LUNG", "macular_degeneration": "H7_AMD", "mood_disorders": "F5_MOOD", "obesity": "E4_OBESITY", "osteoporosis": "M13_OSTEOPOROSIS",
       "pneumonia": "J10_PNEUMONIA", "prostate_cancer": "C3_PROSTATE", "prostatic_hyperplasia": "N14_PROSTHYPERPLA", "psoriasis": "L12_PSORIASIS", "pulmonary_embolism": "I9_PULMEMB",
       "reflux_disease": "K11_REFLUX", "type2_diabetes": "T2D", "varicose_veins": "I9_VARICVE", "venous_thromboembolism": "I9_VTE", "vertigo": "H8_VERTIGO", "breast_cancer": "C3_BREAST",
       "any_cancer": "C3_CANCER", "tia": "I9_TIA", "cardiomyopathy": "I9_CARDMYO", "peptic_ulcer": "K11_GASTRODUOULC"}
SEL = dict(l.rstrip("\n").split("\t") for l in open(E + "endpoints_selected.tsv")); assert all(v in SEL for v in MAP.values())
M = math.log(1.2); ZMIN = 3.5; ZCLEAR = 4.0; CELL = {}; RAW = {}
for f in sorted(glob.glob(E + "*.csv")):
    for x in csv.DictReader(open(f)):
        if x["hr_lag"] != "0": continue
        p, o = x["prior_name"], x["outcome_name"]
        if p not in SEL or o not in SEL or p == o: continue
        try: hr, lo, hi, n = float(x["hr"]), float(x["ci_min"]), float(x["ci_max"]), float(x["N"] or 0)
        except ValueError: continue
        RAW[(p, o)] = hr
        if not (0.02 < hr < 50 and lo > 0 and math.isfinite(hi) and n >= 50): continue
        se = (math.log(hi) - math.log(lo)) / 3.92
        if 0 < se <= 0.5: CELL[(p, o)] = (math.log(hr), se)
def nested(u, v): return u == v or u.startswith(v) or v.startswith(u) or RAW.get((u, v), 1) > 20 or RAW.get((v, u), 1) > 20
def verdict(a, b):
    d = abs(a[0]) - abs(b[0]); s = math.hypot(a[1], b[1])
    if max(abs(a[0]) / a[1], abs(b[0]) / b[1]) < ZCLEAR: return "weak", d, s
    if abs(d) >= M and abs(d) / s >= ZMIN: return (0 if d > 0 else 1), d, s
    if abs(d) + 1.96 * s <= M: return 2, d, s
    return "amb", d, s
QB = json.load(open(D + "out/rl/judge_questions.json")) + json.load(open(D + "out/rl/judge_questions_x.json")); T2 = json.load(open(D + "out/rl/table2.json"))
OUT = []; cnt = collections.Counter()
for q in QB:
    if q["fam"] != "C2D": continue
    form = "cross" if "pid_b" in q else "within"
    if form == "within": x, a, b = T2[q["pid"]]["entity"], q["a"], q["b"]; names = (x, a, b)
    else: xa, xb, y = T2[q["pid"]]["entity"], T2[q["pid_b"]]["entity"], q["target"]; names = (xa, xb, y)
    if not all(n in MAP for n in names): cnt[f"{form}: a condition has no FinnGen endpoint"] += 1; continue
    if form == "within": ca, cb = (MAP[x], MAP[a]), (MAP[x], MAP[b])
    else: ca, cb = (MAP[xa], MAP[y]), (MAP[xb], MAP[y])
    if nested(*ca) or nested(*cb) or nested(ca[1] if form == "within" else ca[0], cb[1] if form == "within" else cb[0]): cnt[f"{form}: nested endpoints"] += 1; continue
    if ca not in CELL or cb not in CELL: cnt[f"{form}: no usable FinnGen estimate"] += 1; continue
    v, d, s = verdict(CELL[ca], CELL[cb]); cnt[f"{form}: matched"] += 1
    OUT.append(dict(qid=q["qid"], split=q["split"], form=form, pid=q["pid"], pid_b=q.get("pid_b"), ukb=int(q["gold"]), fin=v, fin_d=round(d, 4), fin_se=round(s, 4), fin_cells=[list(ca), list(cb)],
                    fin_loghr=[round(CELL[ca][0], 4), round(CELL[cb][0], 4)]))
json.dump(OUT, open(H + "pst/matched.json", "w"))
tab = collections.Counter((r["form"], r["split"], r["ukb"], r["fin"]) for r in OUT); info = dict(map_size=len(MAP), fin_cells=len(CELL), counts=dict(cnt), by={})
for form in ("within", "cross"):
    for sp in ("train", "val", "test", "all"):
        rr = [r for r in OUT if r["form"] == form and (sp == "all" or r["split"] == sp)]; both = [r for r in rr if r["ukb"] in (0, 1) and r["fin"] in (0, 1)]
        info["by"][f"{form}|{sp}"] = dict(n=len(rr), both_directional=len(both), agree=sum(r["ukb"] == r["fin"] for r in both), disagree=sum(r["ukb"] != r["fin"] for r in both),
                                          ukb_dir_fin_none=sum(1 for r in rr if r["ukb"] in (0, 1) and r["fin"] == 2), ukb_none_fin_dir=sum(1 for r in rr if r["ukb"] == 2 and r["fin"] in (0, 1)),
                                          fin_undetermined=sum(1 for r in rr if r["fin"] in ("amb", "weak")))
json.dump(info, open(H + "pst/match_info.json", "w"), indent=1); print(json.dumps(info, indent=1))
