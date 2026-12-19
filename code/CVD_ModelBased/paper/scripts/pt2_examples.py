#!/usr/bin/env python3
"""Real test questions for the project site: for each question design, how the untrained model and the all-designs model answered every test question (transition counts),
and one example per transition drawn by a fixed seed (no hand picking). Reads questions and stored model outputs only (aggregate-derived text; no patient data).
Usage: python pt2_examples.py <paper dir>  ->  <paper dir>/generated/examples.json"""
import json, sys, random, os
import numpy as np
W = "/path/to/workspace/rwe_ukb_expansion_20261130/"; DS = W + "downstream/"; GZ = W + "graded/"; CZ = W + "compose/"; OUT = sys.argv[1].rstrip("/") + "/generated/"
sys.path.insert(0, GZ); import gcommon as C
rng = random.Random(20261202); EX = {}
# 2026-12-10 (project rule: every question displayed in a paper must visibly carry its clinical meaning). The paper's appendix no longer prints the seed-drawn examples
# (they stay in examples.json under "examples" for the site): for every design and transition one test question is CHOSEN for clinical interest from the same pool,
# identified by substrings of its text (exactly one match is required), and printed with the clinical question it bears on. Answers and model replies are read from the
# stored files as before; nothing is typed in except the selection and the gloss.
CL = {("comparison_within", "wrong_to_right"): (("condition angina after baseline. Which baseline biomarker predicts", "A. crp\nB. hdl\n"), "Is inflammation (CRP) or HDL cholesterol the stronger predictor of future angina?"),
      ("comparison_within", "wrong_to_wrong"): (("condition angina after baseline. Which baseline biomarker predicts", "A. ldl\nB. hdl\n"), "Does LDL or HDL cholesterol better predict angina in a population where many people with high LDL are already treated?"),
      ("comparison_cross", "wrong_to_right"): (("NEW diagnoses of sleep_apnoea after baseline", "A. type2_diabetes\nB. ischaemic_heart_disease\n"), "Are people with type 2 diabetes or people with coronary disease more likely to be diagnosed with sleep apnoea later?"),
      ("comparison_cross", "wrong_to_wrong"): (("Consider the baseline biomarker ldl. Which of the two conditions does it predict more strongly", "A. ischaemic_heart_disease\nB. type2_diabetes\n"), "Does LDL cholesterol say more about future coronary disease or about future diabetes? In this cohort low LDL precedes diabetes, and both models keep the textbook answer."),
      ("single_effect", "wrong_to_right"): (("Compare adults with a history of condition angina with adults without it. Is the measurement ldl higher or lower",), "Do people with angina have higher LDL cholesterol? In a treated population it is lower."),
      ("single_effect", "wrong_to_wrong"): (("Consider new diagnoses of condition angina after baseline. Does a higher baseline value of the biomarker ldl go with",), "Does LDL cholesterol measured in mid-life still predict angina when many people are treated?"),
      ("number", "wrong_to_right"): (("already had condition type2_diabetes at baseline", "rate ratio for a NEW diagnosis of ischaemic_heart_disease after baseline"), "By how much does type 2 diabetes raise the rate of coronary disease?"),
      ("number", "wrong_to_wrong"): (("first-time starters of the drug class statin", "measurement ldl change after the first prescription"), "By how much does LDL cholesterol fall after a first statin prescription? The trained model moves in the right direction but stays far too small."),
      ("list", "wrong_to_right"): (("history of condition myocardial_infarction", "A. apob\nB. ldl_pslope6\nC. hdl\n"), "What sets the routine measurements of heart-attack survivors apart? Treated lipids do, namely apolipoprotein B, the LDL trend and HDL."),
      ("list", "wrong_to_wrong"): (("history of condition type2_diabetes", "A. sbp\nB. tg\nC. sbp_pslope6\n"), "Which routine measurements set people with type 2 diabetes apart from everyone else?"),
      ("multi_fact", "wrong_to_right"): (("1. the rate of a new diagnosis of peripheral_neuropathy_diabetic is more than twice as high", "a higher baseline hdl goes with a LOWER rate of new diagnoses of the condition", "A. cataract\nB. type2_diabetes\n"), "Can a disease be recognised from its cohort profile? A doubled rate of diabetic neuropathy and a protective HDL point to type 2 diabetes."),
      ("multi_fact", "wrong_to_wrong"): (("asthma is raised, but less than twice as high", "heart_failure is more than twice as high"), "Does a doubled rate of heart failure with slightly more asthma point to type 2 diabetes or to chronic obstructive lung disease?")}
USED = set()
def user(x): return [m["content"] for m in x["messages"] if m["role"] == "user"][-1]
def trans(rows, tag=None):          # rows: (question, before_ok, after_ok, extra)
    out = {"n": len(rows), "counts": {}, "examples": {}, "clinical": {}}
    for k, (b, a) in (("wrong_to_right", (0, 1)), ("right_to_right", (1, 1)), ("right_to_wrong", (1, 0)), ("wrong_to_wrong", (0, 0))):
        g = [r for r in rows if (int(r[1]), int(r[2])) == (b, a)]; out["counts"][k] = len(g)
        if g: r = rng.choice(g); out["examples"][k] = dict(question=user(r[0]), **r[3])
        if (tag, k) in CL:
            subs, why = CL[(tag, k)]; m = [r for r in g if all(s_ in user(r[0]) for s_ in subs)]; assert len(m) == 1, (tag, k, len(m)); USED.add((tag, k))
            out["clinical"][k] = dict(question=user(m[0][0]), why=why, **m[0][3])
    return out
def letters(suite, st, fa, fb, tag):
    S = [x for x in json.load(open(suite)) if x["set"] == st]; A = json.load(open(fa)); B = json.load(open(fb)); PA = dict(zip(A["ids"], A["pred"])); PB = dict(zip(B["ids"], B["pred"])); L = "ABCDEF"
    EX[tag] = trans([(x, PA[x["id"]] == x["gold"], PB[x["id"]] == x["gold"], dict(gold=L[x["gold"]], before=L[PA[x["id"]]], after=L[PB[x["id"]]])) for x in S if x["id"] in PA and x["id"] in PB], tag)
letters(DS + "suite.json", "ukb_test_within", DS + "out/base.json", DS + "out/sft_alld.json", "comparison_within")
letters(DS + "suite.json", "ukb_test_cross", DS + "out/base.json", DS + "out/sft_alld.json", "comparison_cross")
letters(DS + "suite_eff.json", "eff_test", DS + "out/eff_base.json", DS + "out/eff_sft_alld.json", "single_effect")
letters(CZ + "match_suite.json", "match_test", DS + "out/match_base.json", DS + "out/match_sft_alld.json", "multi_fact")
num = json.load(open(GZ + "num_test.json")); lst = json.load(open(GZ + "list_test.json")); RA = json.load(open(GZ + "out/base.json"))["replies"]; RB = json.load(open(GZ + "out/alld.json"))["replies"]
def ns(R, r): return C.score_num(R[r["id"]], r["gold"], r["fam"], r["scale"]) or 0.0
import math
def show(r): return round(math.exp(r["gold"]), 2) if r["scale"] == "ratio" else round(r["gold"], 3)
EX["number"] = trans([(r, ns(RA, r) >= 0.5, ns(RB, r) >= 0.5, dict(gold=show(r), before=RA[r["id"]].strip()[:40], after=RB[r["id"]].strip()[:40], score_before=round(100 * ns(RA, r)), score_after=round(100 * ns(RB, r)))) for r in num], "number"); EX["number"]["note"] = "right = number score of at least 50 (the score of always answering the family's typical value is about 50)"
def ls(R, r): return C.score_list(R[r["id"]], r["gains"], r["best"]) or 0.0
EX["list"] = trans([(r, ls(RA, r) >= 0.8, ls(RB, r) >= 0.8, dict(gold="".join(C.LET[i] for i in sorted(r["best"])), before=RA[r["id"]].strip()[:40], after=RB[r["id"]].strip()[:40], score_before=round(100 * ls(RA, r)), score_after=round(100 * ls(RB, r)))) for r in lst], "list"); EX["list"]["note"] = "right = the three chosen targets carry at least 80% of the effect of the best three"
json.dump(EX, open(OUT + "examples.json", "w"), indent=1, ensure_ascii=False)
def tx(t): return str(t).replace("\\", "/").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#").replace("\n\n", "\\\\ ").replace("\n", "\\\\ ")
NAME = {"comparison_within": "Comparison, 2 targ.", "comparison_cross": "Comparison, 2 ent.", "single_effect": "Single effect", "number": "Number", "list": "List", "multi_fact": "Multi-fact"}; L = ["% generated by scripts/pt2_examples.py - do not edit (test questions chosen for clinical interest, one per design and transition; see CL in the script)"]
assert USED == set(CL), set(CL) - USED
for k, nm in NAME.items():
    for tr, lab in (("wrong_to_right", "wrong before, right after training"), ("wrong_to_wrong", "wrong before and after")):
        e = EX[k]["clinical"].get(tr)
        if e: L.append("\\paragraph{%s (%s).} {\\small \\textbf{%s}\\\\ %s\\\\ \\emph{Answer} %s. \\emph{Untrained} %s. \\emph{Trained} %s.}\n" % (nm, lab, tx(e["why"]), tx(e["question"]), tx(e["gold"]), tx(e["before"]), tx(e["after"])))
open(OUT + "examples.tex", "w").write("\n".join(L)); T = ["% generated by scripts/pt2_examples.py - do not edit"]
for k, nm in NAME.items(): c = EX[k]["counts"]; T.append("%s & %s & %s & %s & %s & %s \\\\" % (nm, format(EX[k]["n"], ","), format(c["wrong_to_right"], ","), format(c["right_to_right"], ","), format(c["right_to_wrong"], ","), format(c["wrong_to_wrong"], ",")))
open(OUT + "transitions.tex", "w").write("\n".join(T) + "\n\\bottomrule\n")
for k, v in EX.items(): print(k, v["n"], v["counts"])
