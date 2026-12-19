#!/usr/bin/env python3
"""Numbers of the 2026-12-08 revision of the post-training paper (review memo: prior-conflict and population-specific experiments). Nothing is typed by hand.
Reads  rwe_ukb_expansion_20261130/downstream/out/exposure_report.json   (x91_exposure_report.py: exposure experiment + effect-modification label controls)
       rwe_ukb_expansion_20261130/downstream/pst/match_info.json        (ps10_match.py: UK Biobank disease-course comparisons answered by FinnGen as well)
Writes <paper>/generated/numbers_rev.tex (macros \\nrv...; a value that does not exist yet is written as ??).
Usage: python3 scripts/pt2_numbers_rev.py"""
import json, os
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/acl2027_rwe_posttrain_v2/"; DS = "/path/to/workspace/rwe_ukb_expansion_20261130/downstream/"
J = json.load(open(DS + "out/exposure_report.json")); M = {}
if not J.get("validation", {}).get("complete"):
    raise SystemExit("Final tables require a validated complete report: run x91_exposure_report.py --require-complete first")
def sgn(v, nd=1): s = f"{abs(v):.{nd}f}"; return ("+" if round(v, nd) >= 0 else "$-$") + s
def put(k, v, nd=1, sign=False, intg=False): M[k] = "??" if v is None else (f"{int(round(v)):,}" if intg else sgn(v, nd) if sign else f"{v:.{nd}f}")
def put3(k, v, sign=False):
    v = v if isinstance(v, list) else [None, None, None]; put(k, v[0], sign=sign); put(k + "Lo", v[1], sign=sign); put(k + "Hi", v[2], sign=sign)
# ---- effect modification
B = J["B"]; put("EmN", B["n"], intg=True); put("EmDirN", B["n_directional"], intg=True); put("EmHighRiskShare", B["stronger_in_higher_risk_group"]); put("EmAllWrong", B["all_three_untrained_wrong"])
put("EmNoneN", B["n_none"], intg=True); put("EmLowRule", B["lower_risk_rule"]); put3("EmBlindRule", B["blind_rule"]); put("EmMixedN", B["mixed_questions"], intg=True)
for a, nm in (("base7", "BaseSeven"), ("base14", "BaseFourteen"), ("base_q3", "BaseQthree"), ("noEM", "NoEm"), ("EM", "Em"), ("emSHF", "EmShf"), ("emEP", "EmEp"), ("INV", "Inv")):
    r = B.get(a) or {}; put3(f"Em{nm}Fc", r.get("forced")); put(f"Em{nm}PicksHigh", r.get("picks_higher_risk")); put(f"Em{nm}Three", r.get("three_option")); put(f"Em{nm}SaysNone", r.get("says_none"))
    put(f"Em{nm}Runs", len(B["runs"].get(a, [])) or None, intg=True)
for k, nm in (("EM-base7", "EmVsBase"), ("EM-noEM", "EmVsNoEm"), ("EM-emSHF", "EmVsShf"), ("EM-emEP", "EmVsEp"), ("emEP-emSHF", "EpVsShf"), ("emSHF-base7", "ShfVsBase"), ("EM-blind_rule", "EmVsBlind"), ("emEP-blind_rule", "EpVsBlind")):
    put3(f"Em{nm}", B.get(k), sign=True)
# ---- exposure
for e, en in (("XV", "Xv"), ("XF", "Xf")):
    A = J["A"].get(e) or {}
    put(f"{en}TrueRuns", len((A.get("runs") or {}).get("true", [])) or None, intg=True); put(f"{en}PermRuns", len((A.get("runs") or {}).get("perm", [])) or None, intg=True)
    for form, fn in (("one", "One"), ("two", "Two")):
        F = A.get(form) or {}
        for sub, sn in (("all", "All"), ("pw", "Pw"), ("pw3", "PwThree")):
            for part, pn in (("IN", "In"), ("OUT", "Out"), ("IN2", "InBoth"), ("IN0", "InNone")):
                r = F.get(f"{sub}|{part}") or {}; k = f"{en}{fn}{sn}{pn}"
                put(k + "N", r.get("n"), intg=True); put(k + "Rule", r.get("rule"))
                for a, an in (("base", "Base"), ("ref", "Ref"), ("perm", "Perm"), ("matched", "Matched"), ("matched2", "MatchedTwo"), ("true", "True")): put3(k + an, r.get(a))
                for a, an in (("true-perm", "TrueVsPerm"), ("true-matched", "TrueVsMatched"), ("true-matched2", "TrueVsMatchedTwo"), ("true-ref", "TrueVsRef"), ("perm-ref", "PermVsRef"), ("true-base", "TrueVsBase")): put3(k + an, r.get(a), sign=True)
            put3(f"{en}{fn}{sn}DdPerm", F.get(f"{sub}|IN-OUT of true-perm"), sign=True); put3(f"{en}{fn}{sn}DdRef", F.get(f"{sub}|IN-OUT of true-ref"), sign=True)
EB = json.load(open(DS + "out/exposure_build.json")); put("XvRowsN", EB["rows"]["XV"], intg=True); put("XfRowsN", EB["rows"]["XF"], intg=True); put("XInEntN", EB["in_entities"], intg=True); put("XOutEntN", EB["out_entities"], intg=True)
put("XvDEqualsGold", EB["xv_D_equals_gold"]); put("XvPermSame", EB["xv_perm_same_as_true"]); put("XfPermSame", EB["xf_perm_same_as_true"])
EC = json.load(open(DS + "out/em_controls_build.json")); put("EmShfSame", EC["F_WXS_emSHF"]["em_same_as_truth_pct"]); put("EmEpSame", EC["F_WXS_emEP"]["em_same_as_truth_pct"]); put("EmTrainRowsN", EC["F_WXS_emEP"]["em_rows"], intg=True)
MC = json.load(open(DS + "out/exposure_matched_build.json"))
put("XvTrueNone", 100 * MC["global_none"]["true"] / MC["total_extra"])
put("XvReassignedNone", 100 * MC["global_none"]["reassigned"] / MC["total_extra"])
put("XvMatchedChanged", 100 - MC["same_label_pct"])
put("XvMatchedSingletonN", MC["singleton_rows"], intg=True)
put("XvMatchedMixedN", MC["mixed_label_rows"], intg=True)
# second label draw of the matched control (t51_build_exposure_matched.py --seed 20261210 --tag _d2), one training seed
MC2 = json.load(open(DS + "out/exposure_matched_build_d2.json")); put("XvMatchedTwoChanged", 100 - MC2["same_label_pct"])
_m1 = {r["id"]: r["messages"][-1]["content"] for r in json.load(open(DS + "train/X_V_matched.json"))}; _m2 = {r["id"]: r["messages"][-1]["content"] for r in json.load(open(DS + "train/X_V_matched_d2.json"))}
assert set(_m1) == set(_m2); put("XvMatchedDrawDiffN", sum(_m1[i] != _m2[i] for i in _m1), intg=True)
put("XvMatchedTwoRuns", len(((J["A"].get("XV") or {}).get("runs") or {}).get("matched2", [])) or None, intg=True)
# ---- the same comparison in two cohorts (UK Biobank, FinnGen)
I = json.load(open(DS + "pst/match_info.json"))["by"]; w, c = I["within|all"], I["cross|all"]
n = w["both_directional"] + c["both_directional"]; ag = w["agree"] + c["agree"]
put("FinPairN", w["n"] + c["n"], intg=True); put("FinPairDirN", n, intg=True); put("FinPairAgreeN", ag, intg=True); put("FinPairAgree", 100 * ag / n); put("FinPairDisagreeN", n - ag, intg=True)
put("FinPairDisagreeTestN", I["within|test"]["disagree"] + I["cross|test"]["disagree"], intg=True)
# ---------------------------------------------------------------- appendix tables (formatting with the paper's marks: \up / \dn / \same by interval)
def ok(k): return M.get(k, "??") != "??"
def c(k): return M[k] if ok(k) else "n/a"
def val(k): return float(M[k].replace("$-$", "-").replace("+", "").replace(",", ""))
def dcell(k):
    if not ok(k): return "n/a"
    if not (ok(k + "Lo") and ok(k + "Hi")): return M[k]
    lo, hi = val(k + "Lo"), val(k + "Hi"); mark = "\\up" if lo > 0 else "\\dn" if hi < 0 else "\\same"
    return f"{mark}{{{M[k]}}} {{\\scriptsize[{M[k + 'Lo']}, {M[k + 'Hi']}]}}"
T = [r"\begin{table}[h]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
     r"Model (7B unless named) & FC & High & 3-opt & None \\", r"\midrule",
     f"\\rf{{Always the lower-risk group}} & \\rf{{{c('EmLowRule')}}} & \\rf{{0.0}} & & \\\\", f"\\rf{{Commonest training answer}} & \\rf{{{c('EmBlindRule')}}} & & & \\\\", r"\addlinespace"]
for lab, nm in (("Untrained", "BaseSeven"), ("Untrained, Qwen2.5-14B", "BaseFourteen"), ("Untrained, Qwen3-14B", "BaseQthree"), ("Comparisons only", "NoEm"), (r"\ours + group questions, true", "Em"), (r"\quad permuted across entities", "EmEp"), (r"\quad shuffled within family", "EmShf")):
    if ok(f"Em{nm}Fc"): T.append(f"{lab} & {c(f'Em{nm}Fc')} & {c(f'Em{nm}PicksHigh')} & {c(f'Em{nm}Three')} & {c(f'Em{nm}SaysNone')} \\\\")
T += [r"\midrule", f"True $-$ permuted & \\multicolumn{{4}}{{l}}{{{dcell('EmEmVsEp')}}} \\\\", f"True $-$ shuffled & \\multicolumn{{4}}{{l}}{{{dcell('EmEmVsShf')}}} \\\\", f"True $-$ commonest answer & \\multicolumn{{4}}{{l}}{{{dcell('EmEmVsBlind')}}} \\\\",
      r"\bottomrule", r"\end{tabular}",
      r"\caption{In which of two groups of people an effect is stronger (Qwen2.5-7B unless named). The \nrvEmDirN{} directional test questions are about entities never trained on, out of \nrvEmN{} in total, of which \nrvEmNoneN{} have ``no clear difference''. FC is forced choice (chance 50). High is the share of answers that pick the group at higher baseline risk, which is \nrvEmHighRiskShare\% in the cohort. 3-opt is three-option accuracy on all questions, and None is the share of ``no clear difference'' answers. Trained rows average two runs, and the comparison-only repeats also redraw training questions. Differences are in forced choice, with 95\% intervals over entity clusters. Green with \upm{} marks an interval above zero, red with \dnm{} one below zero, and grey one that includes zero.}",
      r"\label{tab:em}", r"\end{table}"]
open(P + "generated/tab_em.tex", "w").write("\n".join(T) + "\n")
T = [r"\begin{table*}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}lllrrrrrl@{}}", r"\toprule",
     r"Evidence & Form & Entities & $n$ & Rule & No evidence & Control & True & True $-$ control \\", r"\midrule"]
for e, en, elab in (("XV", "Xv", "verdicts"), ("XF", "Xf", "facts")):
    for fn, flab in (("Two", "2 entities"), ("One", "2 targets")):
        for sn, slab in (("Pw", "prior-wrong"), ("All", "all")):
            for pn, plab in (("In", "with evidence"), ("Out", "without")):
                k = f"{en}{fn}{sn}{pn}"
                if not ok(k + "True"): continue
                control = "Matched" if e == "XV" else "Perm"
                T.append(f"{elab} & {flab}, {slab} & {plab} & {c(k + 'N')} & \\rf{{{c(k + 'Rule')}}} & {c(k + 'Ref')} & {c(k + control)} & {('' if pn == 'Out' else '')}{c(k + 'True')} & {dcell(k + 'TrueVs' + control)} \\\\")
        T.append(r"\addlinespace")
T += [r"\bottomrule", r"\end{tabular}",
      r"\caption{Evidence about test entities in training, scored by forced choice on UK Biobank directional test comparisons, with \nrvXInEntN{} test entities with evidence and \nrvXOutEntN{} without. Verdicts are the third region's answer to the same comparison (\nrvXvRowsN{} training rows), and facts are the third region's single-effect answers about the entity (\nrvXfRowsN{} rows). The control permutes labels within matched templates for verdicts and reassigns evidence from another entity for facts. No evidence is the model trained without these rows. All trained arms average two seeds. Rule is the entity-blind target rule, which scores 50 with two entities. Prior-wrong means that both other untrained backbones answer wrongly. Intervals resample entity clusters. Green with \upm{} marks an interval above zero, red with \dnm{} one below zero, and grey one that includes zero.}",
      r"\label{tab:exposure}", r"\end{table*}"]
open(P + "generated/tab_exposure.tex", "w").write("\n".join(T) + "\n")
# Individual seeds on fixed question sets; the main intervals condition on these fits.
T = [r"\begin{table}[h]", r"\centering\small", r"\begin{tabular}{lrrr}", r"\toprule", "Arm & Seed 0 & Seed 1 & Mean " + chr(92)*2, r"\midrule"]
for exp, label in (("XV", "Verdicts"), ("XF", "Facts")):
    cell = J["A"][exp]["two"]["pw|IN"]
    for arm, alabel in (("ref", "no evidence"), ("perm", "reassigned"), ("matched", "matched"), ("true", "true")):
        runs = J["A"][exp]["runs"].get(arm, [])
        if not runs: continue
        vals = [cell[arm + "_seeds"][run] for run in runs]
        assert len(vals) == 2, (exp, arm, runs)
        T.append(f"{label}, {alabel} & {vals[0]:.1f} & {vals[1]:.1f} & {cell[arm][0]:.1f} " + r"\\")
for arm, label in (("noEM", "Groups, no group training"), ("EM", "Groups, true"), ("emEP", "Groups, permuted"), ("emSHF", "Groups, shuffled")):
    vals = J["B"][arm]["seeds"]
    assert len(vals) == 2, (arm, vals)
    T.append(f"{label} & {vals[0]:.1f} & {vals[1]:.1f} & {J['B'][arm]['forced'][0]:.1f} " + r"\\")
T += [r"\bottomrule", r"\end{tabular}", r"\caption{Individual seeds for the added diagnostics (forced choice, chance 50). The verdict and fact rows use the prior-wrong two-entity questions with evidence, and the group rows use all directional effect-modification test questions. The no-group-training repeats also redraw the comparison questions. Variation is descriptive, since the main intervals resample entity clusters, not seeds.}", r"\label{tab:revision-seeds}", r"\end{table}"]
open(P + "generated/tab_revision_seeds.tex", "w").write("\n".join(T) + "\n")
open(P + "generated/numbers_rev.tex", "w").write("".join(f"\\newcommand{{\\nrv{k}}}{{{v}}}\n" for k, v in sorted(M.items())))
print(len(M), "macros;", sum(v == "??" for v in M.values()), "missing;", {k: M[k] for k in ("EmBaseSevenFc", "EmEmFc", "EmBlindRule", "EmAllWrong", "FinPairAgree", "FinPairDirN", "FinPairDisagreeN", "FinPairDisagreeTestN")})
