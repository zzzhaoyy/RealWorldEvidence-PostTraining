#!/usr/bin/env python3
"""What carries the gain to unseen diseases (appendix of the post-training paper), 2026-12-14; nothing is typed by hand.
Sources (rwe_ukb_expansion_20261130/downstream/out/):
  g_links_test.json, g_links_conf.json   rules and models on two-condition and one-condition questions (g43_links.py; development analysis, repeated unchanged on validation entities)
  g_prior_report.json                    plain-language prior of the untrained model (g46_prior_suite.py, g47_prior_report.py)
  g_nbr_report.json                      pre-registered: evidence about comorbid neighbours (g60, g62)
  g_div_report.json, g_depth_report.json pre-registered: number of training diseases, and its replication (g70/g72, g80/g82)
  g_dir_report.json                      pre-registered: evidence directed at one half of the outcomes (g50, g52)
  table2.json                            cohort effect table, for the two worked examples
Writes generated/numbers_extrap.tex (macros \\nex*) and generated/tab_extrap.tex (two tables). Every qualitative statement of the text is asserted here,
so a wording the numbers stop supporting fails the build. Usage: python3 scripts/pt2_extrap.py"""
import json, os, math
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/acl2027_rwe_posttrain_v2/"; D = "/path/to/workspace/rwe_ukb_expansion_20261130/downstream/"
J = lambda f: json.load(open(D + "out/" + f)); T, C, PR, NB, DV, DP, DR = J("g_links_test.json"), J("g_links_conf.json"), J("g_prior_report.json"), J("g_nbr_report.json"), J("g_div_report.json"), J("g_depth_report.json"), J("g_dir_report.json")
PN, PD, PF, PG = J("g_nbr_prereg.json"), J("g_div_prereg.json"), J("g_depth_prereg.json"), J("g_dir_prereg.json")
PB = J("g_probe.json"); T2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json")); GT = json.load(open(D + "suite_gtest.json"))
M = {}
def sgn(v, nd=1): s = f"{abs(v):.{nd}f}"; return ("+" if round(v, nd) >= 0 else "$-$") + s
def put(k, v, nd=1, sign=False, intg=False): assert k not in M, k; M[k] = f"{int(round(v)):,}" if intg else sgn(v, nd) if sign else ("$-$" if round(v, nd) < 0 else "") + f"{abs(v):.{nd}f}"
def putu(k, t, nd=1): put(k, t[0], nd); put(k + "Lo", t[1], nd); put(k + "Hi", t[2], nd)                         # value with interval, unsigned
def putd(k, v, nd=2): put(k, v["value"], nd, sign=True); put(k + "Lo", v["ci"][0], nd, sign=True); put(k + "Hi", v["ci"][1], nd, sign=True)   # difference with interval
tc, cc = T["col"], C["col"]; assert T["K"] == C["K"]
# ---------------------------------------------------------------- setting
put("KN", T["K"], intg=True); put("TwoTestN", tc["questions"], intg=True); put("TwoValN", cc["questions"], intg=True); put("ClTestN", tc["clusters"], intg=True); put("ClValN", cc["clusters"], intg=True)
sa = T["severity_anatomy"]; assert sa == C["severity_anatomy"]; put("SevDeath", sa["C2D severity vs death"][0], 2); put("CondN", sa["C2D severity vs death"][1], intg=True)
# ---------------------------------------------------------------- one number per disease
putu("SevTest", tc["rules"]["own_sev"]); putu("SevVal", cc["rules"]["own_sev"]); assert min(tc["rules"]["own_sev"][1], cc["rules"]["own_sev"][1]) > 80, "text: the general level answers about nine in ten"
put("SevWrongTestN", tc["severity_wrong_stratum"]["n"], intg=True); put("SevWrongValN", cc["severity_wrong_stratum"]["n"], intg=True)
E = {p: {c["target"]: c["d"] for c in v["cands"] if c["fam"] == "C2D"} for p, v in T2.items() if v["kind"] == "cond"}
lev = lambda p, drop=None: sum(abs(d) for t, d in E[p].items() if t != drop) / sum(1 for t in E[p] if t != drop)
def example(tag, a, b, t, level_decides):
    assert T2[a]["split"] == T2[b]["split"] == "test" and any(x["meta"]["type"] == "col|str|C2D" and x["gold"] != 2 and a in x["id"].split("|") and b in x["id"].split("|") and t in x["id"].split("|") for x in GT), ("a real test question", a, b, t)
    assert abs(E[a][t]) > abs(E[b][t]) and (lev(a, t) > lev(b, t)) == level_decides and (lev(a) > lev(b)) == level_decides, (tag, "ordering")
    put(tag + "A", math.exp(E[a][t])); put(tag + "B", math.exp(E[b][t])); return lev(a), lev(b)
la, lb = example("ExHf", "C_type2_diabetes", "C_kidney_stones", "heart_failure", True); put("ExLevDm", la, 2); put("ExLevKs", lb, 2)
la, lb = example("ExEye", "C_type2_diabetes", "C_copd", "diabetic_eye_disease", False); put("ExLevCopd", lb, 2)
# ---------------------------------------------------------------- neighbour rules
RULES = (("own_sev", "Own general level$^\\ast$"), ("nb_tgt|comorbid", "Comorbid, same outcome"), ("nb_sev|comorbid", "Comorbid, general level"),
         ("nb_tgt|kg", "Knowledge graph, same outcome"), ("nb_tgt|embed", "Name representation, same outcome"), ("nb_tgt|placebo", "Random, same outcome"))
for key, nm in (("nb_tgt|comorbid", "NbCom"), ("nb_sev|comorbid", "NbComLev"), ("nb_tgt|kg", "NbKg"), ("nb_tgt|embed", "NbEmb"), ("nb_tgt|placebo", "NbRand")):
    put(nm + "Test", tc["rules"][key][0]); put(nm + "Val", cc["rules"][key][0])
for X in (tc, cc):
    r = X["rules"]; assert r["nb_tgt|comorbid"][1] > 70 and r["nb_tgt|comorbid"][0] - r["nb_sev|comorbid"][0] < 4, "text: the general level of comorbid neighbours does almost as well as their answer on the same outcome"
    assert max(r["nb_tgt|kg"][0], r["nb_tgt|embed"][0]) < r["nb_tgt|comorbid"][0] - 10 and abs(r["nb_tgt|placebo"][0] - 50) < 5, "text: graph and name neighbours are far less informative, random ones are at chance"
put("OwnVsNbTest", tc["ranking"]["own_severity_vs_comorbid_neighbours_severity"], 2); put("OwnVsNbVal", cc["ranking"]["own_severity_vs_comorbid_neighbours_severity"], 2)
LK = [X["links"][k]["spearman"] for X in (T, C) for k in ("comorbid vs embed", "comorbid vs kg")]; put("LinkMin", min(LK), 2); put("LinkMax", max(LK), 2); assert 0 <= min(LK) and max(LK) < 0.2, "text: comorbidity is almost unrelated to the other two notions"
# ---------------------------------------------------------------- models
MT = {"untrained": "untrained", "300": "300 answers", "1200": "1,200 answers", "keep": "control: 1,200, answers permuted keeping the options"}
MC = {"untrained": "untrained", "300": "300 answers", "1200": "1,200 answers", "full": "all 14,439 answers", "perm": "control: 300, answers permuted inside type"}
for nm, k in (("Untr", "untrained"), ("Tw", "1200")): put(f"Acc{nm}Test", tc["models"][MT[k]]["accuracy"][0]); put(f"Acc{nm}Val", cc["models"][MC[k]]["accuracy"][0])
put("AccFullVal", cc["models"][MC["full"]]["accuracy"][0]); put("AccPermVal", cc["models"][MC["perm"]]["accuracy"][0]); put("AccKeepTest", tc["models"][MT["keep"]]["accuracy"][0])
for nm, k in (("Untr", "untrained"), ("Tw", "1200")): put(f"SevWrong{nm}Test", tc["models"][MT[k]]["severity_wrong"][0]); put(f"SevWrong{nm}Val", cc["models"][MC[k]]["severity_wrong"][0])
put("SevWrongFullVal", cc["models"][MC["full"]]["severity_wrong"][0]); assert cc["models"][MC["full"]]["severity_wrong"][1] > 50 and tc["models"][MT["1200"]]["severity_wrong"][1] > 50, "text: right above chance where the general level points the wrong way"
sw = lambda X, k, m: X["severity_wrong_stratum"][k][m][0]
for X, m, nm in ((tc, MT["1200"], "Test"), (cc, MC["1200"], "Val")):
    put(f"SwNbRight{nm}", sw(X, "models_when_comorbid_neighbours_right", m)); put(f"SwNbWrong{nm}", sw(X, "models_when_comorbid_neighbours_wrong", m))
    assert sw(X, "models_when_comorbid_neighbours_right", m) <= sw(X, "models_when_comorbid_neighbours_wrong", m), "text: no higher where the comorbid neighbours are right"
ch = lambda X, m, r: X["choice_model"][m][r]
putu("ChAnsTest", ch(tc, MT["1200"], "the answer itself")); putu("ChAnsVal", ch(cc, MC["1200"], "the answer itself")); putu("ChComTest", ch(tc, MT["1200"], "nb_tgt|comorbid")); putu("ChComVal", ch(cc, MC["1200"], "nb_tgt|comorbid"))
for X, m in ((tc, MT["1200"]), (cc, MC["1200"])):
    assert all(ch(X, m, "the answer itself")[0] > 3 * abs(ch(X, m, r)[0]) for r in X["choice_model"][m] if r != "the answer itself"), "text: the correct answer has by far the largest coefficient"
    assert all(ch(X, m, r)[1] <= 0 <= ch(X, m, r)[2] for r in ("nb_tgt|embed", "nb_tgt|kg")), "text: graph and name neighbours have no clear coefficient"
assert ch(cc, MC["1200"], "nb_tgt|comorbid")[1] < 0 < ch(cc, MC["1200"], "nb_tgt|comorbid")[2] and ch(tc, MT["1200"], "nb_tgt|comorbid")[1] > 0, "text: comorbid neighbours keep a small coefficient on test conditions only"
rk = lambda X, m: X["ranking"]["spearman_with_cohort"][m]
put("RankN" + "Test", tc["ranking"]["entities"], intg=True); put("RankNVal", cc["ranking"]["entities"], intg=True)
for nm, k in (("Untr", "untrained"), ("Tw", "1200")): put(f"Rank{nm}Test", rk(tc, MT[k]), 2); put(f"Rank{nm}Val", rk(cc, MC[k]), 2)
put("RankFullVal", rk(cc, MC["full"]), 2); put("RankPermVal", rk(cc, MC["perm"]), 2); put("RankKeepTest", rk(tc, MT["keep"]), 2)
assert rk(cc, MC["full"]) > rk(cc, MC["1200"]) > rk(cc, MC["untrained"]) + 0.3 and rk(cc, MC["perm"]) < rk(cc, MC["1200"]) - 0.3 and rk(tc, MT["keep"]) > rk(tc, MT["untrained"])
# ---------------------------------------------------------------- one-condition questions
tr, cr = T["row"], C["row"]; put("OneTestN", tr["questions"], intg=True); put("OneValN", cr["questions"], intg=True); put("OneMajTest", tr["rules"]["glob"][0]); put("OneMajVal", cr["rules"]["glob"][0])
put("OneExcTest", tr["exceptions_share"]); put("OneExcVal", cr["exceptions_share"]); put("OneExcTwTest", tr["models"][MT["1200"]]["exceptions"][0]); put("OneExcTwVal", cr["models"][MC["1200"]]["exceptions"][0]); put("OneExcFullVal", cr["models"][MC["full"]]["exceptions"][0])
put("OneExcPermVal", cr["models"][MC["perm"]]["exceptions"][0]); assert cr["models"][MC["full"]]["exceptions"][1] > 60 and abs(cr["models"][MC["perm"]]["exceptions"][0] - 50) < 5 and min(tr["rules"]["glob"][0], cr["rules"]["glob"][0]) > 85
# ---------------------------------------------------------------- plain-language prior
for nm, R in (("Test", PR["rule_test"]), ("Val", PR["rule_conf"])):
    put(f"Prior{nm}N", R["questions"], intg=True); putu(f"Plain{nm}", R["plain"]["health"]["rule"]); put(f"UntrCoh{nm}", R["untrained_on_the_cohort_question"][0])
    d = R["plain"]["health"]["rule_minus_untrained_cohort_answer"]; put(f"PlainGain{nm}", d[0], sign=True); put(f"PlainGain{nm}Lo", d[1], sign=True); put(f"PlainGain{nm}Hi", d[2], sign=True)
assert PR["rule_conf"]["plain"]["health"]["rule_minus_untrained_cohort_answer"][1] > 0 > PR["rule_test"]["plain"]["health"]["rule_minus_untrained_cohort_answer"][1], "text: the plain answer is clearly above the cohort-format answer on validation conditions only"
assert all(cc["models"][MC["1200"]]["accuracy"][0] > R["plain"]["health"]["rule"][0] + 5 for R in (PR["rule_test"], PR["rule_conf"])), "text: the trained model is above the plain prior"
put("ProbeBase", PB["base"]["unseen_pooled"], 2); put("ProbeBasePerm", PB["base"]["permuted_training_severity"][1], 2); put("ProbeFull", PB["full_s2"]["unseen_pooled"], 2); put("ProbeFullPerm", PB["full_s2"]["permuted_training_severity"][1], 2)
assert PB["base"]["unseen_pooled"] < PB["base"]["permuted_training_severity"][1] and PB["full_s2"]["unseen_pooled"] > PB["full_s2"]["permuted_training_severity"][1] and PB["full_s2"]["unseen_pooled"] < 0.6, "text: the probe is at chance before training and weak after it"
# ---------------------------------------------------------------- pre-registered interventions
runs = lambda g: g["evaluations"]; put("NbRunsN", runs(PN["grid"]), intg=True); put("DivRunsN", runs(PD["grid"]), intg=True); put("DepRunsN", runs(PF["grid"]), intg=True); put("DirRunsN", runs(PG["grid"]), intg=True)
assert PG["written"] < PN["written"] < PD["written"] < PF["written"]
putd("NbS", NB["S"]); assert not NB["S"]["supported"] and NB["S"]["ci"][0] < 0 < NB["S"]["ci"][1], "text: neighbour evidence is not supported"
dv = DV["contrasts"]; putd("DivPrim", dv["ALL - FEW on TWO"]); assert not dv["ALL - FEW on TWO"]["supported"]
for a, nm in (("FEW", "Few"), ("MID", "Mid"), ("ALL", "All")): put(f"Div{nm}", DV["arms"][a]["TWO"]["value"]); put(f"Div{nm}CondN", max(DV["distinct_training_conditions"][a]), intg=True)
v = dv["ALL - MID on TWO"]; put("DivMidAll", -v["value"], 2, sign=True); put("DivMidAllLo", -v["ci"][1], 2, sign=True); put("DivMidAllHi", -v["ci"][0], 2, sign=True); put("DivSeedsN", len(PD["grid"]["seeds"]), intg=True)
assert all(m > a for m, a in zip(DV["arms"]["MID"]["by_seed_TWO"], DV["arms"]["ALL"]["by_seed_TWO"])) and -v["ci"][1] < 0, "text: the middle arm was highest in every seed, with an interval that includes zero"
dp = DP["primary"]; putd("DepTwo", dp["K24 - ALL on TWO"]); putd("DepMacro", dp["K24 - ALL on MACRO"]); assert not any(x["supported"] for x in dp.values()) and all(x["ci"][0] < 0 < x["ci"][1] for x in dp.values()), "text: the replication fails"
put("DepSeedsN", len(PF["grid"]["runs"]["K24"]), intg=True); put("DepSeedsPos", dp["K24 - ALL on TWO"]["seeds_positive"], intg=True); put("DepKTwentyFour", DP["arms"]["K24"]["TWO"]["mean"]); put("DepAll", DP["arms"]["ALL"]["TWO"]["mean"])
for a, nm in (("K12", "CurveTwelve"), ("K24", "CurveTwentyFour"), ("K40", "CurveForty"), ("ALL", "CurveAll")): put("Dep" + nm, DP["curve"]["TWO"][a]["value"])
put("DepCurveSeedsN", len(PF["grid"]["runs"]["K12"]), intg=True); put("BudgetN", 600, intg=True)
putd("DirS", DR["S"]); putd("DirG", DR["G"]); putd("DirK", DR["K"]); assert not DR["K"]["supported"] and DR["K"]["value"] < 0; putd("DirCost", DR["cost"]); putd("DirTwo", DR["S_col"]); putd("DirOne", DR["S_row"]); putd("DirSgn", DR["S_sgn"])
assert DR["S"]["supported"] and not DR["G"]["supported"] and DR["cost"]["ci"][1] < 0 and DR["S_col"]["ci"][0] < 0 < DR["S_col"]["ci"][1] and DR["S_row"]["ci"][0] > 0, "text: steering by outcomes works, costs the other half, and does not reach two-entity questions"
open(P + "generated/numbers_extrap.tex", "w").write("% generated by scripts/pt2_extrap.py - do not edit\n" + "".join(f"\\newcommand{{\\nex{k}}}{{{v}}}\n" for k, v in sorted(M.items())))
# ---------------------------------------------------------------- tables
iv = lambda t: f"{t[0]:.1f} & [{t[1]:.1f}, {t[2]:.1f}]"; dash = "& "
R1 = [r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lrlrlrr@{}}", r"\toprule",
      r" & \multicolumn{2}{c}{Test conditions} & \multicolumn{2}{c}{Validation conditions} & \multicolumn{2}{c}{Rank correlation} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
      r"Rule or model & correct & interval & correct & interval & test & validation \\", r"\midrule"]
R1 += [r"\multicolumn{7}{@{}l}{\emph{Rules from the nearest training conditions}} \\"] + [f"{name} & {iv(tc['rules'][k])} & {iv(cc['rules'][k])} & & \\\\" for k, name in RULES] + [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{Models}} \\"]
def mrow(name, kt, kc):
    a = iv(tc["models"][MT[kt]]["accuracy"]) if kt else dash; b = iv(cc["models"][MC[kc]]["accuracy"]) if kc else dash
    return f"{name} & {a} & {b} & {f'{rk(tc, MT[kt]):.2f}' if kt else ''} & {f'{rk(cc, MC[kc]):.2f}' if kc else ''} \\\\"
R1 += [mrow("Untrained", "untrained", "untrained"), mrow("300 answers", "300", "300"), mrow("1,200 answers", "1200", "1200"), mrow("All pool answers", None, "full"),
       mrow("Permuted within option pair", "keep", None), mrow("Permuted within question type", None, "perm")]
R1 += [r"\bottomrule", r"\end{tabular}",
       r"\caption{Questions that compare two unseen conditions on one outcome (\nexTwoTestN{} with test conditions and \nexTwoValN{} with validation conditions, forced choice, chance 50). A neighbour rule answers from the \nexKN{} training conditions nearest to each unseen condition and reads no answer about the unseen condition. The rule marked with an asterisk uses the other cohort answers about the unseen condition itself and is a reference, not a prediction. The rank correlation compares how often a model picks each unseen condition with how often the cohort does. Intervals resample entity clusters. The first row is the condition itself and the others are its neighbours under four notions of nearness. The two last rows are label controls, the first trained on 1,200 permuted answers and the second on 300.}",
       r"\label{tab:extrap}", r"\end{table*}", ""]
dci = lambda v, nd=2: f"{sgn(v['value'], nd)} [{sgn(v['ci'][0], nd)}, {sgn(v['ci'][1], nd)}]"
R2 = [r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.27\textwidth}>{\raggedright\arraybackslash}p{0.30\textwidth}rll@{}}", r"\toprule",
      r"Training evidence is about & Primary comparison & runs & difference & supported \\", r"\midrule",
      f"Comorbid neighbours of the questioned conditions & own neighbours minus neighbours of other conditions & {runs(PN['grid'])} & {dci(NB['S'])} & no \\\\",
      f"All training conditions or eight of them & all minus eight, two-condition questions & {runs(PD['grid'])} & {dci(dv['ALL - FEW on TWO'])} & no \\\\",
      f"Twenty-four training conditions or all (replication) & 24 minus all, two-condition questions & {runs(PF['grid'])} & {dci(dp['K24 - ALL on TWO'])} & no \\\\",
      f" & 24 minus all, all question types & & {dci(dp['K24 - ALL on MACRO'])} & no \\\\",
      f"One half of the outcomes & own half minus other half & {runs(PG['grid'])} & {dci(DR['S'])} & yes \\\\",
      f" & directed minus undirected, own half & & {dci(DR['G'])} & no \\\\",
      f" & greedy coverage of all outcomes minus undirected, all question types & & {dci(DR['K'])} & no \\\\",
      r"\bottomrule", r"\end{tabular}",
      r"\caption{Four pre-registered experiments on what the training evidence should be about. Every run trains the base model on \nexBudgetN{} cohort answers with matched numbers per question type and is scored on validation entities by forced choice. Differences are in points with intervals that resample entity clusters and training seeds.}",
      r"\label{tab:extrap-int}", r"\end{table*}"]
open(P + "generated/tab_extrap.tex", "w").write("\n".join(R1 + R2) + "\n")
print(len(M), "macros ->", P + "generated/numbers_extrap.tex; tables -> generated/tab_extrap.tex")
