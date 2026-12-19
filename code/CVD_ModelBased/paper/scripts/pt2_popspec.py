#!/usr/bin/env python3
"""Population-specific training numbers of the post-training paper (review memo 2026-12-08, item 2.5), 2026-12-10; nothing is typed by hand.
Sources (rwe_ukb_expansion_20261130/downstream/out/): popspec_build.json (t60_build_popspec.py: shared questions, splits, disagreements),
popspec_report.json (t61_popspec_report.py: answers of the paired models on the shared test questions whose verdicts differ; bootstrap over entity clusters).
Writes acl2027_rwe_posttrain_v2/generated/numbers_popspec.tex (macros \\nps*). Usage: python3 scripts/pt2_popspec.py"""
import json, os
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/acl2027_rwe_posttrain_v2/"; D = "/path/to/workspace/rwe_ukb_expansion_20261130/downstream/out/"
B = json.load(open(D + "popspec_build.json")); R = json.load(open(D + "popspec_report.json")); M = {}
def sgn(v, nd=1): s = f"{abs(v):.{nd}f}"; return ("+" if round(v, nd) >= 0 else "$-$") + s
def put(k, v, nd=1, sign=False, intg=False): assert k not in M, k; M[k] = "??" if v is None else (f"{int(round(v)):,}" if intg else sgn(v, nd) if sign else f"{v:.{nd}f}")
def put3(k, v): put(k, v[0], sign=True); put(k + "Lo", v[1], sign=True); put(k + "Hi", v[2], sign=True)
# ---------------------------------------------------------------- bank: questions in both cohorts
put("TrainN", B["train_rows"], intg=True); put("TrainDiffN", B["train_rows_answer_differs"], intg=True)
for f, fn in (("within", "Within"), ("cross", "Cross"), ("sub1", "SubOne"), ("sub2", "SubTwo")):
    t = B["shared"][f]["test"]; put(f"Agree{fn}", 100 * (1 - t["disagree"] / t["shared"])); put(f"Shared{fn}N", t["shared"], intg=True)
tt = [B["shared"][f]["test"] for f in ("within", "cross", "sub1", "sub2")]; put("AgreeAll", 100 * (1 - sum(t["disagree"] for t in tt) / sum(t["shared"] for t in tt)))
put("TestSharedN", sum(t["shared"] for t in tt), intg=True)
put("TrainNoneUkb", 100 * B["train_gold_shares"]["ukb"]["2"] / B["train_rows"]); put("TrainNoneAou", 100 * B["train_gold_shares"]["aou"]["2"] / B["train_rows"])
C = R["counts"]; put("DisN", C["dis"], intg=True); put("DisAouNoneN", C["aou_none"], intg=True); put("DisUkbNoneN", C["ukb_none"], intg=True); put("DisOppN", C["opposite"], intg=True)
put("Clusters", R["clusters"], intg=True)
# ---------------------------------------------------------------- answers on the disagreement questions
MN = {"base": "Base", "P_UKB": "Ukb", "P_AOU": "Aou", "P_UKB_shf": "UkbShf", "P_AOU_shf": "AouShf", "sft": "Sft"}
SC = {"dis": "Dis", "aou_none": "AouNone", "ukb_none": "UkbNone", "opposite": "Opp", "agree": "Agree"}
for m, mn in MN.items():
    for s, sn in SC.items():
        r = R["models"][m][s]; put(f"{sn}{mn}SaysAou", r["says_aou"][0]); put(f"{sn}{mn}SaysUkb", r["says_ukb"][0]); put(f"{sn}{mn}SaysNone", r["says_none"])
    put(f"{mn}Seeds", R["models"][m]["dis"]["seeds"], intg=True)
for s, sn in SC.items():
    if s == "agree": continue
    put3(f"{sn}GapAou", R["diffs"][f"P_AOU - P_UKB | {s} | aou"]); put3(f"{sn}GapUkb", R["diffs"][f"P_AOU - P_UKB | {s} | ukb"])
    put3(f"{sn}ShfGapAou", R["diffs"][f"P_AOU_shf - P_UKB_shf | {s} | aou"]); put3(f"{sn}DdAou", R["diffs"][f"DD true-shf | {s} | aou"]); put3(f"{sn}DdLean", R["diffs"][f"DD true-shf | {s} | lean"])
    put3(f"{sn}GapLean", R["diffs"][f"P_AOU - P_UKB | {s} | lean"])
    put(f"{sn}BothTrue", R["both_follow"][f"true | {s}"]["pct"][0]); put(f"{sn}BothShf", R["both_follow"][f"shf | {s}"]["pct"][0])
put3("AgreeGapAou", R["diffs"]["P_AOU - P_UKB | agree | aou"])
put3("AouOnlyGapAou", R["diffs"]["P_AOU - P_UKB | aou1_aouonly | aou"]); put3("AouOnlyShfGapAou", R["diffs"]["P_AOU_shf - P_UKB_shf | aou1_aouonly | aou"])
put("AouOnlyN", C["aou1_aouonly"], intg=True)
# ---------------------------------------------------------------- the UK Biobank test sets (gold: UK Biobank)
for m, mn in (("P_UKB", "Ukb"), ("P_AOU", "Aou"), ("P_UKB_shf", "UkbShf"), ("P_AOU_shf", "AouShf")):
    u = R["ukb_sets"][m]; put(f"UkbTest{mn}Within", u["ukb_test_within"]); put(f"UkbTest{mn}Cross", u["ukb_test_cross"]); put(f"UkbTest{mn}Sub", u["sub_test"]); put(f"UkbTest{mn}SaysNone", u["says_none"])
# wording checks: the text says the true-answer gap is mostly answer shares, and that the item-level remainder is small but present on the score margin
g, sh, dd, ddl = R["diffs"]["P_AOU - P_UKB | dis | aou"], R["diffs"]["P_AOU_shf - P_UKB_shf | dis | aou"], R["diffs"]["DD true-shf | dis | aou"], R["diffs"]["DD true-shf | dis | lean"]
assert g[1] > 0 and sh[1] > 0 and sh[0] > 0.5 * g[0], "text: most of the gap is answer shares"
assert dd[1] < 0 < dd[2] and ddl[1] > 0, "text: remainder unclear on the answer, positive on the score margin"
# ---------------------------------------------------------------- appendix table: which cohort's answer each model gives, by kind of disagreement
T = [r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
     r" & \multicolumn{2}{c}{AoU none} & \multicolumn{2}{c}{UKB none} & \multicolumn{2}{c}{opposite} & \multicolumn{2}{c}{agree} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}",
     f"7B model ($n$) & \\multicolumn{{2}}{{c}}{{{C['aou_none']}}} & \\multicolumn{{2}}{{c}}{{{C['ukb_none']}}} & \\multicolumn{{2}}{{c}}{{{C['opposite']}}} & \\multicolumn{{2}}{{c}}{{{C['agree']:,}}} \\\\",
     r" & UKB & AoU & UKB & AoU & UKB & AoU & \multicolumn{2}{c}{right} \\", r"\midrule"]
for m, lab in (("base", "untrained"), ("sft", "main model (UKB+MIMIC)"), ("P_UKB", "shared, UKB answers"), ("P_AOU", "shared, AoU answers"), ("P_UKB_shf", "shared, UKB shuffled"), ("P_AOU_shf", "shared, AoU shuffled")):
    r = R["models"][m]
    T.append(f"{lab} & " + " & ".join(f"{r[s]['says_ukb'][0]:.1f} & {r[s]['says_aou'][0]:.1f}" for s in ("aou_none", "ukb_none", "opposite")) + f" & \\multicolumn{{2}}{{c}}{{{r['agree']['says_aou'][0]:.1f}}} \\\\")
T += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Shared test questions, with unseen entities and identical text in both cohorts. Cells give the share of answers equal to the UK Biobank (UKB) and to the All of Us (AoU) verdict, by how the verdicts differ. Under ``AoU none'', AoU finds no clear difference and UKB a direction. ``Shared'' models are trained on the \npsTrainN{} shared training questions, with \npsUkbSeeds{} seeds for true answers and \npsUkbShfSeeds{} for shuffled answers. Intervals in the text come from a bootstrap over \npsClusters{} entity clusters.}",
      r"\label{tab:popspec}", r"\end{table*}"]   # full width since 2026-12-10: nine columns were 52 pt too wide for one column
open(P + "generated/tab_popspec.tex", "w").write("\n".join(T) + "\n")
open(P + "generated/numbers_popspec.tex", "w").write("".join(f"\\newcommand{{\\nps{k}}}{{{v}}}\n" for k, v in sorted(M.items())))
print(len(M), "macros;", sum(v == "??" for v in M.values()), "missing")
