#!/usr/bin/env python3
"""Answer budget and question selection (appendix of the post-training paper), 2026-12-13; nothing is typed by hand.
Sources (rwe_ukb_expansion_20261130/downstream/out/):
  g_conf_report.json   pre-registered grid, 4 rounds of 300 answers (g32_conf_report.py)
  g_small_report.json  pre-registered grid, 5 rounds of 60 answers (g34_small_report.py)
  g_efficiency.json    untrained and full-pool references on the same validation test (g36_efficiency.py; descriptive, not pre-registered)
  g_ppl_report.json    development runs with perplexity-based draws inside a type (g35_ppl_report.py; test entities, not confirmatory)
  g_PPLT_s0_sel.json   error of the current model on the pool, by round
Writes generated/numbers_acq.tex (macros \\nacq*), generated/tab_acq.tex (two tables) and figures/pt2_acq.pdf (+ preview). Every qualitative statement of the
text is asserted here, so a wording the numbers stop supporting fails the build. Usage: python3 scripts/pt2_acq.py"""
import json, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pt2_figkit import Cv, C, num
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/acl2027_rwe_posttrain_v2/"; D = "/path/to/workspace/rwe_ukb_expansion_20261130/downstream/"
G = json.load(open(D + "out/g_conf_report.json")); S = json.load(open(D + "out/g_small_report.json")); E = json.load(open(D + "out/g_efficiency.json")); L = json.load(open(D + "out/g_ppl_report.json"))
PG = json.load(open(D + "out/g_conf_prereg.json")); PS = json.load(open(D + "out/g_small_prereg.json")); POOL_ERR = [x["estimated_error"]["model_wrong_in_pool_pct"] for x in json.load(open(D + "out/g_PPLT_s0_sel.json"))["rounds"]]
M = {}
def sgn(v, nd=1): s = f"{abs(v):.{nd}f}"; return ("+" if round(v, nd) >= 0 else "$-$") + s
def put(k, v, nd=1, sign=False, intg=False): assert k not in M, k; M[k] = f"{int(round(v)):,}" if intg else sgn(v, nd) if sign else f"{v:.{nd}f}"
def put3(k, d, lo, hi, nd=1): put(k, d, nd, sign=True); put(k + "Lo", lo, nd, sign=True); put(k + "Hi", hi, nd, sign=True)
# ---------------------------------------------------------------- setting
assert G["questions"] == S["questions"] == E["questions"] and G["clusters"] == S["clusters"] and G["scored_types"] == S["scored_types"] == E["types"]
assert PG["grid"]["seeds"] == PS["grid"]["seeds"] and PG["written"] < PS["written"]
put("PoolN", E["full_pool"]["answers"], intg=True); put("TypesN", L["n_types"], intg=True); put("TestN", G["questions"], intg=True); put("ScoredTypesN", G["scored_types"], intg=True); put("ClustersN", G["clusters"], intg=True)
put("SeedsN", len(PG["grid"]["seeds"]), intg=True); put("GridRoundsN", PG["grid"]["rounds"], intg=True); put("GridBatchN", PG["grid"]["batch"], intg=True); put("SmallRoundsN", PS["grid"]["rounds"], intg=True); put("SmallBatchN", PS["grid"]["batch"], intg=True)
put("GridMaxN", PG["grid"]["rounds"] * PG["grid"]["batch"], intg=True); put("SmallMaxN", PS["grid"]["rounds"] * PS["grid"]["batch"], intg=True); put("GridStepsN", PG["grid"]["steps"], intg=True)
put("GridRunsN", len(PG["grid"]["arms"]) * len(PG["grid"]["seeds"]), intg=True); put("SmallRunsN", len(PS["grid"]["arms"]) * len(PS["grid"]["seeds"]), intg=True)
# ---------------------------------------------------------------- pre-registered comparisons
PRIM = ("DEF", "BALU", "DEFU", "HBOS")
for R, tag in ((S, "Small"), (G, "Grid")):
    for a in PRIM:
        v = R["primary"][f"{a} - BAL"]; assert not v["supported"] and v["ci_cluster_seed"][0] < 0 < v["ci_cluster_seed"][1], ("text: no primary comparison is supported", tag, a)
    ds = [R["primary"][f"{a} - BAL"]["diff"] for a in PRIM]; put(f"{tag}PrimMin", min(ds), 2, sign=True); put(f"{tag}PrimMax", max(ds), 2, sign=True)
    v = R["secondary"]["BAL - PROP"]["mean_rounds"]; put3(f"{tag}BalVsProp", v["diff"], *v["ci_cluster_seed"], nd=2)
    put(f"{tag}Bal", R["arms"]["BAL"]["mean_rounds"]); put(f"{tag}Prop", R["arms"]["PROP"]["mean_rounds"])
assert S["secondary"]["BAL - PROP"]["mean_rounds"]["ci_cluster_seed"][0] > 0, "text: with 60 to 300 answers equal per type is above random draws"
assert G["secondary"]["BAL - PROP"]["mean_rounds"]["ci_cluster_seed"][0] < 0, "text: with 300 to 1,200 answers no difference from random draws is detected"
put("PrimN", len(PRIM), intg=True)
# ---------------------------------------------------------------- answer budget against the full pool
put("Base", E["untrained"]["score"]); put("Full", E["full_pool"]["score"]); put("FullStepsN", E["full_pool"]["steps"], intg=True)
row = {(r["grid"][:5], r["arm"], r["answers"]): r for r in E["rows"]}; SM, GR = "small", "first"
NAME = {60: "Sixty", 120: "OneTwenty", 180: "OneEighty", 240: "TwoForty", 300: "ThreeHundred", 600: "SixHundred", 900: "NineHundred", 1200: "TwelveHundred"}
for g, ns in ((SM, (60, 120, 180)), (GR, (300, 600, 900, 1200))):
    for n in ns:
        for arm, an in (("BAL", "Bal"), ("PROP", "Prop")):
            r = row[(g, arm, n)]; put(f"Score{an}{NAME[n]}", r["score"]); put(f"Share{an}{NAME[n]}", r["share_of_full_pool_gain_pct"], 0)
r = row[(GR, "BAL", 1200)]; put("ShareBalTwelveHundredLo", r["share_ci"][0], 0); put("ShareBalTwelveHundredHi", r["share_ci"][1], 0); put3("FullVsBalTwelve", r["full_minus_arm"], *r["full_minus_arm_ci"])
assert r["full_minus_arm_ci"][0] > 0, "text: the full pool stays above 1,200 answers"
put("PoolPctTwelve", 100 * 1200 / E["full_pool"]["answers"]); put("PoolPctThree", 100 * 300 / E["full_pool"]["answers"])
for n in (120, 180): assert row[(SM, "BAL", n)]["share_of_full_pool_gain_pct"] > 1.7 * row[(SM, "PROP", n)]["share_of_full_pool_gain_pct"], "text: about twice the share of random draws at 120 and 180 answers"
assert abs(row[(GR, "BAL", 1200)]["share_of_full_pool_gain_pct"] - row[(GR, "PROP", 1200)]["share_of_full_pool_gain_pct"]) < 3, "text: the two rules meet at 1,200 answers"
# ---------------------------------------------------------------- perplexity development runs
A = L["arms"]; mean = lambda a: sum(A[a][r]["macro_fc"] for r in A[a]) / len(A[a]); dif = lambda a: L["differences"][f"{a}-BAL@mean"]
PPL = (("PPLA", "perplexity, more often in weak types"), ("PPLT", "perplexity, only in types the model fails"), ("PPLX", "half by perplexity, half uniform"),
       ("PPLR", "perplexity relative to untrained"), ("PPLE", "entropy of the model's answer"), ("PPLS", "in proportion to perplexity"), ("PPLH", "highest perplexity first"), ("PPLL", "lowest perplexity first"))
put("PplBal", mean("BAL")); put("PplUntrained", L["untrained"]["macro_fc"]); put("PplTestN", L["directional"], intg=True); put("PplArmsN", len(PPL), intg=True)
for a, _ in PPL:
    d = dif(a); assert d["ci_clusters_seeds"][0] <= 0, ("text: no perplexity rule is above uniform draws", a)
for a, nm in (("PPLH", "High"), ("PPLL", "Low"), ("PPLS", "Soft"), ("PPLA", "Best")):
    d = dif(a); put3(f"Ppl{nm}", d["diff"], *d["ci_clusters_seeds"]); put(f"Ppl{nm}Mean", mean(a))
for a in ("PPLH", "PPLL", "PPLS"): assert dif(a)["ci_clusters_seeds"][1] < 0, ("text: clearly below uniform draws", a)
assert max(dif(a)["diff"] for a, _ in PPL) == dif("PPLA")["diff"], "text: the best perplexity rule is the graded one"
put("PplSoftROne", A["PPLS"]["1"]["macro_fc"]); put("PplBalROne", A["BAL"]["1"]["macro_fc"]); put("PplSoftRTwo", A["PPLS"]["2"]["macro_fc"]); put("PplBalRTwo", A["BAL"]["2"]["macro_fc"])
ty = lambda x, t: (x["types"][t] if not isinstance(x["types"][t], dict) else x["types"][t]["fc"]); T = sorted(L["untrained"]["types"])
below = lambda a: sum(ty(A[a]["1"], t) < ty(L["untrained"], t) for t in T); put("PplSoftBelowN", below("PPLS"), intg=True); put("PplBalBelowN", below("BAL"), intg=True)
gr = lambda a, g: A[a]["1"]["groups"][g]; put("PplSoftEm", gr("PPLS", "effect modification")); put("PplBalEm", gr("BAL", "effect modification")); put("PplSoftTwoStr", gr("PPLS", "two entities, stronger")); put("PplBalTwoStr", gr("BAL", "two entities, stronger"))
assert gr("PPLS", "effect modification") > gr("BAL", "effect modification") + 10 and gr("PPLS", "two entities, stronger") < gr("BAL", "two entities, stronger") - 10 and below("PPLS") > below("BAL")
for k, v in zip(("Zero", "One", "Two", "Three"), POOL_ERR): put(f"PoolErr{k}", v)
assert POOL_ERR[0] > 2 * POOL_ERR[1] > 2 * POOL_ERR[3]
open(P + "generated/numbers_acq.tex", "w").write("% generated by scripts/pt2_acq.py - do not edit\n" + "".join(f"\\newcommand{{\\nacq{k}}}{{{v}}}\n" for k, v in sorted(M.items())))
# ---------------------------------------------------------------- tables
ci = lambda lo, hi, nd=2: f"[{sgn(lo, nd)}, {sgn(hi, nd)}]"
def cell(R, a):
    if a == "BAL": return f"{R['arms'][a]['mean_rounds']:.1f} & &"
    if a not in R["arms"]: return "& &"
    if a == "PROP": v = R["secondary"]["BAL - PROP"]["mean_rounds"]; d, lo, hi = -v["diff"], -v["ci_cluster_seed"][1], -v["ci_cluster_seed"][0]
    elif a in PRIM: v = R["primary"][f"{a} - BAL"]; d, (lo, hi) = v["diff"], v["ci_cluster_seed"]
    else: return f"{R['arms'][a]['mean_rounds']:.1f} & &"
    return f"{R['arms'][a]['mean_rounds']:.1f} & {sgn(d, 2)} & {ci(lo, hi)}"
ROWS = (("PROP", "Random draws from the pool"), ("BAL", "Equal per type"), ("DEF", "By deficit$^\\dagger$"), ("ONE", "By deficit, diagnosed once"), ("BALU", "Equal per type, belief gap inside$^\\dagger$"),
        ("DEFU", "By deficit, belief gap inside$^\\dagger$"), ("HBOS", "HBO signals$^\\dagger$"))
T1 = [r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{5pt}", r"\begin{tabular}{@{}lrrlrrl@{}}", r"\toprule",
      r" & \multicolumn{3}{c}{\nacqSmallBatchN{} to \nacqSmallMaxN{} answers} & \multicolumn{3}{c}{\nacqGridBatchN{} to \nacqGridMaxN{} answers} \\ \cmidrule(lr){2-4}\cmidrule(l){5-7}",
      r"Selection rule & score & \multicolumn{2}{l}{minus equal per type} & score & \multicolumn{2}{l}{minus equal per type} \\", r"\midrule"]
T1 += [f"{name} & {cell(S, a)} & {cell(G, a)} \\\\" for a, name in ROWS]
T1 += [r"\bottomrule", r"\end{tabular}",
       r"\caption{Two pre-registered experiments on which cohort answers to request. The score is forced choice between the two directions on \nacqTestN{} validation questions, averaged over \nacqScoredTypesN{} question types and over the rounds of an experiment, with \nacqSeedsN{} training seeds per rule. Intervals resample entity clusters and seeds. A dagger marks the \nacqPrimN{} primary comparisons, none of which is supported after Holm correction. The rule diagnosed once was run only with the larger budget.}",
       r"\label{tab:acq}", r"\end{table*}", ""]
T2 = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.38\columnwidth}rrl@{}}", r"\toprule", r"Draw inside a type & runs & score & minus uniform \\", r"\midrule",
      f"Uniform & {len(A['BAL']['1']['seeds'])} & {mean('BAL'):.1f} & \\\\"]
for a, name in PPL:
    d = dif(a); T2.append(f"{name[0].upper() + name[1:]} & {len(A[a]['1']['seeds'])} & {mean(a):.1f} & {sgn(d['diff'])} {ci(*d['ci_clusters_seeds'], nd=1)} \\\\")
T2 += [r"\bottomrule", r"\end{tabular}",
       r"\caption{Development runs with perplexity-based draws inside a question type, with equal numbers per type and four rounds of 300 questions. The score is forced choice on \nacqPplTestN{} test questions, averaged over \nacqTypesN{} types and the four rounds. These runs use the test entities of the main experiments and are not confirmatory.}",
       r"\label{tab:acq-ppl}", r"\end{table}"]
open(P + "generated/tab_acq.tex", "w").write("\n".join(T1 + T2) + "\n")
# ---------------------------------------------------------------- figure: accuracy against the number of answers
def figure():
    c = Cv(500, 384); x0, x1, yt, yb = 58, 470, 46, 274; lo, hi = 50, 95
    Y = lambda v: yb - (v - lo) / (hi - lo) * (yb - yt); X = lambda n: x0 + 14 + math.sqrt(n / 1200) * (x1 - x0 - 30)
    for t in (50, 60, 70, 80, 90): c.line(x0, Y(t), x1, Y(t), C["grid"], 1.1); c.text(x0 - 8, Y(t) + 5, f"{t}", 14.5, fill=C["ink2"], anchor="end")
    for n in (60, 180, 300, 600, 900, 1200): c.line(X(n), yb, X(n), yb + 5, C["line"], 1.2); c.text(X(n), yb + 22, f"{n:,}", 14.5, fill=C["ink2"], anchor="middle")
    c.text((x0 + x1) / 2, yb + 44, "cohort answers used in training", 14.5, fill=C["ink2"], anchor="middle")
    b, f = E["untrained"]["score"], E["full_pool"]["score"]
    c.line(x0, Y(f), x1, Y(f), C["g"], 1.6, "2 4"); c.text(x1 - 4, Y(f) - 7, f"all {E['full_pool']['answers']:,} answers {num(f)}", 14.5, "bold", C["g"], "end")
    c.line(x0, Y(b), x1, Y(b), C["n"], 1.6, "6 4"); c.text(x1 - 4, Y(b) - 7, f"untrained {num(b)}", 14.5, "bold", C["n"], "end")
    for arm, col in (("PROP", C["e"]), ("BAL", C["a"])):
        ps = [(X(n), Y(row[(SM, arm, n)]["score"])) for n in (60, 120, 180, 240, 300)]; pg = [(X(n), Y(row[(GR, arm, n)]["score"])) for n in (300, 600, 900, 1200)]
        c.poly(ps, col, 2.4, "5 4"); c.poly(pg, col, 3.0)
        for p in ps: c.dot(p[0], p[1], col, 4.6, hollow=True, sw=2.0)
        for p in pg: c.dot(p[0], p[1], col, 5.6)
    r = row[(GR, "BAL", 1200)]; c.text(x1 - 4, Y(r["score"]) - 13, f"{r['share_of_full_pool_gain_pct']:.0f}% of the full gain", 14.5, "bold", C["a"], "end")
    c.text(x0 - 34, 20, "forced choice on unseen entities (%)", 14.5, fill=C["ink2"])
    r = row[(SM, "BAL", 120)]; c.text(X(120) - 4, Y(r["score"]) - 14, f"{r['share_of_full_pool_gain_pct']:.0f}%", 14.5, "bold", C["a"], "middle")
    r = row[(SM, "PROP", 120)]; c.text(X(120) + 16, Y(r["score"]) + 22, f"{r['share_of_full_pool_gain_pct']:.0f}%", 14.5, "bold", C["e"], "middle")
    yl = yb + 76; c.dot(x0 + 6, yl - 5, C["a"], 5.6); c.text(x0 + 18, yl, "equal per type", 14.5, fill=C["ink2"]); c.dot(x0 + 150, yl - 5, C["e"], 5.6); c.text(x0 + 162, yl, "random draws", 14.5, fill=C["ink2"])
    yl += 24; c.dot(x0 + 6, yl - 5, C["mute"], 4.6, hollow=True, sw=2.0); c.text(x0 + 18, yl, "60 per round", 14.5, fill=C["ink2"]); c.dot(x0 + 150, yl - 5, C["mute"], 5.6); c.text(x0 + 162, yl, "300 per round", 14.5, fill=C["ink2"])
    os.makedirs(P + "figures/preview", exist_ok=True); c.save(P + "figures/pt2_acq", P + "figures/preview/acq_en.png", 1.6, "acq")
figure()
print(len(M), "macros ->", P + "generated/numbers_acq.tex; tables -> generated/tab_acq.tex; figure -> figures/pt2_acq.pdf")
