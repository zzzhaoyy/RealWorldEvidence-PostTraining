#!/usr/bin/env python3
"""Perplexity on held-out entities and evidence targets (PEG), appendix of the post-training paper, 2026-12-16; nothing is typed by hand. The result is negative.
Sources (rwe_ukb_expansion_20261130/downstream/): k20_peg_core.py (algorithm, constants, question universe), out/k_closure.json, out/k_peg_prereg.json,
out/k_peg_report.json (27 runs with 3,600 questions and the full-size pair; frozen k32_peg_report.py), out/l_swap_prereg.json and out/l_swap_report.json (replication of
the training target on exchanged entities; frozen l22_swap_report.py).
Writes generated/numbers_peg.tex (macros \\npeg*) and generated/tab_peg.tex. Every qualitative statement of the text is asserted here.
Usage: <venv>/bin/python scripts/pt2_peg.py"""
import json, os, sys
import numpy as np
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/acl2027_rwe_posttrain_v2/"; D = "/path/to/workspace/rwe_ukb_expansion_20261130/downstream/"; sys.path.insert(0, D)
import k20_peg_core as K, k30_peg_run as R, l20_swap_run as L
M = {}
def sgn(v, nd=1): s = f"{abs(v):.{nd}f}"; return ("+" if round(v, nd) >= 0 else "$-$") + s
def put(k, v, nd=1, sign=False, intg=False): assert k not in M, k; M[k] = f"{int(round(v)):,}" if intg else sgn(v, nd) if sign else f"{v:.{nd}f}"
def put3(k, e, nd=1): put(k, e["value"], nd, sign=True); put(k + "Lo", e["ci"][0], nd, sign=True); put(k + "Hi", e["ci"][1], nd, sign=True)
C = json.load(open(D + "out/k_closure.json")); Q = json.load(open(D + "out/k_peg_prereg.json")); X = json.load(open(D + "out/k_peg_report.json")); ME, PR = X["measures"], X["primary"]
W = json.load(open(D + "out/l_swap_report.json")); WQ = json.load(open(D + "out/l_swap_prereg.json")); assert Q["written"] < WQ["written"]
# ---------------------------------------------------------------- setting
U = K.universe(); Z = K.patterns(U); cmp_ = [x for x in U if x["meta"]["type"].split("|")[0] in ("row", "col")]
put("EffectsN", C["n_effects"], intg=True); put("DecidedN", len(C["q"]), intg=True); put("OpenN", len(C["open"]), intg=True); put("PoolCmpQN", sum(1 for x in K.POOL if x["meta"]["type"].split("|")[0] in ("row", "col")), intg=True); put("UniCmpQN", len(cmp_), intg=True); assert sum(1 for x in cmp_ if x["meta"].get("pool")) == sum(1 for x in K.POOL if x["meta"]["type"].split("|")[0] in ("row", "col"))
put("PatternsN", len(Z), intg=True); put("FloorPct", 100 * K.RHO, 0); put("SeedsN", len(R.S5), intg=True); put("SizeN", R.ARMS["PEGe"][0], intg=True); put("StepsN", R.ARMS["PEGe"][1], intg=True); put("FullN", R.ARMS["FPEG"][0], intg=True); put("FullStepsN", R.ARMS["FPEG"][1], intg=True)
put("FullSeedsN", len(R.ARMS["FPEG"][2]), intg=True); put("RunsN", sum(len(v[2]) for a, v in R.ARMS.items() if a[0] != "F"), intg=True); put("TopBelief", float(np.mean([max(x["meta"]["q3"]) for x in cmp_])), 2)
assert M["TopBelief"] in ("0.98", "0.99"), "text: on decided comparisons the belief over the three answers is nearly certain"
put("TestN", X["size"]["questions"], intg=True); put("TypesN", X["size"]["types"], intg=True); put("WeakN", X["size"]["weak"], intg=True); put("EligN", X["size"]["patterns"], intg=True)
# ---------------------------------------------------------------- first experiment
for (k, e), tag in zip(PR.items(), ("Whole", "Where", "What")): put3("Prim" + tag, e); put("Prim" + tag + "P", e["p_holm"], 3 if e["p_holm"] < .1 else 2); assert not e["supported"], ("text: no primary comparison is supported", k)
m = ME["macro"]; put3("WhereMacro", m["where to write"]); put3("TableVsPool", m["GENh - POOLh"]); put3("FullVsPerm", m["PEGe - PERM"])
assert m["where to write"]["ci"][0] < 0 < m["where to write"]["ci"][1] and ME["weak"]["where to write"]["ci"][0] < 0 < ME["weak"]["where to write"]["ci"][1], "text: perplexity shares change nothing detectable"
assert m["GENh - POOLh"]["ci"][0] < 0 < m["GENh - POOLh"]["ci"][1] and abs(m["PERM"]["value"] - 50) < 2.5 and PR["P3 what to learn, macro"]["ci"][0] > 0, "text: writing from the table equals the pool; permuted answers at chance; the target interval excludes zero before correction"
for a, n in (("untrained", "Base"), ("PERM", "Perm"), ("POOLh", "Pool"), ("GENh", "TabHard"), ("GENe", "TabEv"), ("PEGh", "PplHard"), ("PEGe", "Full"), ("FPOOL", "BigPool"), ("FPEG", "BigFull")): put("A" + n, m[a]["value"])
put3("BigDiff", m["FPEG - FPOOL"]); put3("BigThree", ME["acc3"]["FPEG - FPOOL"]); assert m["FPEG - FPOOL"]["ci"][0] < 0 < m["FPEG - FPOOL"]["ci"][1] and ME["acc3"]["FPEG - FPOOL"]["ci"][1] < 0, "text: at full size no gain in forced choice and a loss in three-option accuracy"
put("BigThreePool", ME["acc3"]["FPOOL"]["value"]); put("BigThreeFull", ME["acc3"]["FPEG"]["value"])
# ---------------------------------------------------------------- replication on exchanged entities
UL = L.universe(); put("SwapTrainEntN", len({e for x in UL for e in x["meta"]["ents"]}), intg=True); put("SwapTestEntN", W["size"]["entities"], intg=True); put("SwapTestN", W["size"]["questions"], intg=True); put("SwapRunsN", len(L.ARMS) * len(L.SEEDS), intg=True)
wm = W["measures"]["macro"]; put("SwapHard", wm["H"]["value"]); put("SwapEv", wm["E"]["value"]); put("SwapCtl", wm["C"]["value"]); put("SwapBase", W["untrained"]["macro"]); put3("SwapDiff", W["primary"]); put("SwapP", W["primary"]["p"], 2); put3("SwapEvVsCtl", wm["E - C"])
assert not W["primary"]["supported"] and W["primary"]["ci"][0] < 0 < W["primary"]["ci"][1] and wm["E - C"]["ci"][0] < 0 < wm["E - C"]["ci"][1], "text: the replication does not support the evidence target"
open(P + "generated/numbers_peg.tex", "w").write("% generated by scripts/pt2_peg.py - do not edit\n" + "".join(f"\\newcommand{{\\npeg{k}}}{{{v}}}\n" for k, v in sorted(M.items())))
# ---------------------------------------------------------------- table
ARM = (("untrained", "Untrained", ""), ("PERM", "Perplexity shares, permuted", r"\addlinespace"), ("POOLh", "Pool, letter", ""), ("GENh", "Table, letter", ""), ("GENe", "Table, belief", ""),
       ("PEGh", "Perplexity shares, letter", ""), ("PEGe", "Perplexity shares, belief", r"\addlinespace"), ("FPOOL", "Whole pool, letter", ""), ("FPEG", "Full size, shares, belief", ""))
MS = ("macro", "weak", "other", "disease", "drug", "gene", "acc3", "nll"); nd = lambda k: 2 if k == "nll" else 1
t = [r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{2.4pt}", r"\begin{tabular}{@{}l" + "r" * len(MS) + "@{}}", r"\toprule",
     r" & \multicolumn{3}{c}{Patterns} & \multicolumn{3}{c}{Unseen entity} & \multicolumn{2}{c}{Three answers} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-9}",
     r"Training questions and target & all types & weak & other & disease & drug & gene & accuracy & NLL \\", r"\midrule"]
for a, name, sep in ARM: t.append(name + " & " + " & ".join(f"{ME[k][a]['value']:.{nd(k)}f}" for k in MS) + r" \\" + sep)
t.append(r"\midrule")
for a, name in (("PEGe - POOLh", "Both changes minus pool"), ("where to write", "Perplexity minus equal shares"), ("what to learn", "Belief minus letter")):
    t.append(name + " & " + " & ".join(sgn(ME[k][a]["value"], nd(k)) for k in MS) + r" \\"); t.append(" & " + " & ".join(r"{\scriptsize [" + sgn(ME[k][a]["ci"][0], nd(k)) + ", " + sgn(ME[k][a]["ci"][1], nd(k)) + "]}" for k in MS) + r" \\")
t += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Writing questions where held-out perplexity is high, and training on the belief of the evidence (Qwen2.5-7B, pre-registered). The first seven rows use \npegSizeN{} questions, \npegStepsN{} steps and \npegSeedsN{} seeds, with 2 seeds for the permuted control. The last two use \npegFullN{} questions, \npegFullStepsN{} steps and \npegFullSeedsN{} seeds. Letter is the answer letter of the rule and belief the belief of the evidence. Scores are forced choice between the two directions on \npegTestN{} questions about validation and test entities, averaged over question types, next to three-option accuracy and the negative log likelihood of the verified answer. Weak patterns are the \npegWeakN{} of \npegEligN{} with the highest held-out perplexity. The primary comparisons are the first difference on all types, the second on weak patterns and the third on all types, and none is supported after Holm correction. Intervals resample entity clusters and seeds.}",
      r"\label{tab:peg}", r"\end{table*}"]
open(P + "generated/tab_peg.tex", "w").write("\n".join(t) + "\n"); print(len(M), "macros -> generated/numbers_peg.tex; generated/tab_peg.tex"); print(" | ".join(f"{k} {v}" for k, v in sorted(M.items())))
