#!/usr/bin/env python3
"""Effect modification of drug response and the timing of the modifier (audit D3, 2026-12-12). No data access: reads the question suite and stored model outputs.

Drug-response questions (family R2B) take the first prescription of a drug class as the index. Their effect-modification versions split people by a group recorded
at the assessment visit (age 60+, obesity, smoking, diabetes, baseline statin / blood-pressure medication, prior ASCVD, hypertension on record, hs-CRP). The first
prescription was not required to come after the assessment visit, so for part of the starters the group is recorded after treatment began. Sex and genetic groups
(polygenic score, APOE e4) do not have this problem.
This script counts the affected questions and repeats the effect-modification scores without them -> out/em_timing.json.
FIRST_RX: share of first prescriptions (all classes, all regions) dated before the assessment visit, as counted once on 2026-12-12 with the toolbox loaders
(620,565 of 1,173,017; the audit reports the same 52.90%). It is a property of the index candidates, not of each analysed cell.
Not done here: re-estimating the affected cells with first prescriptions after the assessment visit only. That needs a new option inside the cohort toolbox."""
import json, collections, numpy as np, os
H = os.path.dirname(os.path.abspath(__file__)) + "/"
FIRST_RX = dict(n=1173017, before=620565, same_day=195, after=552257, classes=57)
FIXED = {"sex", "prs", "apoe4"}                                  # fixed before any prescription
S = json.load(open(H + "suite.json")); J = dict(first_prescriptions=dict(FIRST_RX, before_pct=round(100 * FIRST_RX["before"] / FIRST_RX["n"], 1)), sets={}, bank={})
aff = lambda x: x["meta"].get("family") == "R2B" and x["meta"].get("mod") not in FIXED
for st in sorted({x["set"] for x in S if x["set"].startswith("sub")}):
    E = [x for x in S if x["set"] == st and x.get("core", True)]; A = [x for x in E if aff(x)]
    r = dict(n=len(E), r2b=sum(x["meta"].get("family") == "R2B" for x in E), affected=len(A), affected_gold=dict(collections.Counter(("first", "second", "none")[x["gold"]] for x in A)), scores={})
    for name, runs in (("base", ["base"]), ("noEM", ["div_F_WX", "div_F_WX_r1"]), ("EM", ["div_F_WXS", "div_F_WXS_s1"]), ("emEP", ["div_F_WXS_emEP_s0", "div_F_WXS_emEP_s1"]), ("emSHF", ["div_F_WXS_emSHF_s0", "div_F_WXS_emSHF_s1"])):   # the arms of x91_exposure_report.py, part B
        R = [json.load(open(H + f"out/{r_}.json")) for r_ in runs]; P = [dict(zip(d["ids"], d["pred"])) for d in R]; SC = [dict(zip(d["ids"], d["s0"])) for d in R]
        for lab, Q in (("all", E), ("without_affected", [x for x in E if not aff(x)]), ("affected", A)):
            Q = [x for x in Q if all(x["id"] in p for p in P)]; D = [x for x in Q if x["gold"] != 2]
            if not Q: continue
            r["scores"][f"{name}|{lab}"] = dict(n=len(Q), three_option=round(100 * float(np.mean([[p[x["id"]] == x["gold"] for x in Q] for p in P])), 2), n_dir=len(D),
                                                forced_choice=round(100 * float(np.mean([[int(np.argmax(sc[x["id"]][:2])) == x["gold"] for x in D] for sc in SC])), 2) if D else None)
    J["sets"][st] = r
for tag, f in (("v1", "subgroup"), ("v2", "subgroup_v2")):
    q = json.load(open(f"/path/to/workspace/CVD_ModelBased/discovery/out/{f}/questions.json")); c = collections.Counter((x["split"], x["fam"] == "R2B" and x["mod"] not in FIXED) for x in q)
    J["bank"][tag] = {s: dict(n=c[(s, True)] + c[(s, False)], affected=c[(s, True)]) for s in ("train", "val", "test")}
t = J["sets"]["sub_test"]["scores"]; J["max_abs_change_forced_choice"] = round(max(abs(t[f"{a}|all"]["forced_choice"] - t[f"{a}|without_affected"]["forced_choice"]) for a in ("base", "noEM", "EM", "emEP", "emSHF")), 2)
J["max_abs_change_three_option"] = round(max(abs(t[f"{a}|all"]["three_option"] - t[f"{a}|without_affected"]["three_option"]) for a in ("base", "noEM", "EM", "emEP", "emSHF")), 2)
ref = json.load(open(H + "out/exposure_report.json"))["B"]; assert abs(t["EM|all"]["forced_choice"] - ref["EM"]["forced"][0]) < 0.06 and abs(t["base|all"]["forced_choice"] - ref["base7"]["forced"][0]) < 0.06, (t["EM|all"], ref["EM"]["forced"])   # same numbers as the paper's table
json.dump(J, open(H + "out/em_timing.json", "w"), indent=1)
for k, v in t.items(): print(f"  {k:26s} n {v['n']:4d} three-option {v['three_option']:5.1f} | directional {v['n_dir']:4d} forced choice {v['forced_choice']}")
print("largest change of forced choice when the affected questions are left out:", J["max_abs_change_forced_choice"], "| bank", J["bank"])
