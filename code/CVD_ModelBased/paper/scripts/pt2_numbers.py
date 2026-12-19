#!/usr/bin/env python3
"""One file with every number of the post-training paper and of the project site (2026-12-02), computed from the stored evaluation outputs. No number is typed by hand.
Sources (all model outputs or aggregates; no patient data):
  rwe_ukb_expansion_20261130/downstream/out/direction.json   written by d23_direction.py (forced choice, paired intervals, question-variety arms, confidence)
  .../downstream/out/*.json, suite.json, suite_eff.json       letters, single-effect questions, general medical QA
  .../graded/out, out_val                                    numbers, lists, comparisons answered from two numbers (test / validation entities)
  .../compose/out, match_suite.json                          multi-fact questions
  CVD_ModelBased/discovery/out/mimic/concordance.json        UK Biobank vs MIMIC agreement
Output: <paper dir>/generated/pt2.json and <paper dir>/generated/numbers.tex (one macro per number).  Usage: python pt2_numbers.py <paper dir>"""
import json, os, sys, re
import numpy as np
W = "/path/to/workspace/rwe_ukb_expansion_20261130/"; DS = W + "downstream/"; GZ = W + "graded/"; CZ = W + "compose/"; OUT = sys.argv[1].rstrip("/") + "/generated/"; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, GZ); sys.path.insert(0, CZ); import gcommon as C, kcommon as KC
J = json.load(open(DS + "out/direction.json")); N = {}                     # N: every number, flat, by name
def put(k, v, d=1): N[k] = round(float(v), d) + 0.0          # + 0.0 turns -0.0 into 0.0
def ci(k, t, d=1): N[k] = round(float(t[0]), d) + 0.0; N[k + "Lo"] = round(float(t[1]), d) + 0.0; N[k + "Hi"] = round(float(t[2]), d) + 0.0
SETS = [("UkbW", "UKB within"), ("UkbX", "UKB cross"), ("MimW", "MIMIC within"), ("MimX", "MIMIC cross")]
# ---------- 1. forced choice on unseen entities, three backbones, two cohorts
for a, nm in (("base", "BaseSeven"), ("sft_mean", "SftSeven"), ("sft_s0", "SftSevenSeedZero"), ("sft_s1", "SftSevenSeedOne"), ("sft_all", "SftSevenAll"), ("base14", "BaseFourteen"), ("sft14", "SftFourteen"), ("base_q3", "BaseQthree"), ("sft_q3", "SftQthree"), ("ukb_only", "UkbOnly"), ("mimic_only", "MimicOnly"), ("sft_alld", "Alld"), ("cpt2139", "Cpt")):
    for s, k in SETS: put(f"fc{nm}{s}", J[f"B|{a}"][k])
for a, b, nm in (("sft_mean", "base", "GainSeven"), ("sft14", "base14", "GainFourteen"), ("sft_q3", "base_q3", "GainQthree"), ("ukb_only", "base", "GainUkbOnly"), ("mimic_only", "base", "GainMimicOnly"), ("sft_alld", "base", "GainAlld"), ("rl_v2", "sft_hard", "LetterRlVsCtl"), ("sft_all", "sft_s0", "GainMoreData")):
    for s, k in SETS: ci(f"fc{nm}{s}", J[f"B|{a}-{b}"][k])
# the reference that knows nothing about the entity ("target rule": the target whose effect is typically larger over the training entities). It exists for the one-entity form only.
for s_, k_ in (("UkbW", "UKB within"), ("MimW", "MIMIC within")):
    put(f"fcRule{s_}", J["B|rule"][k_]); put(f"fcRuleRight{s_}N", J["B|rule_n"][k_][0], 0); put(f"fcRuleWrong{s_}N", J["B|rule_n"][k_][1], 0)
    for a, nm in (("base", "BaseSeven"), ("sft_mean", "SftSeven"), ("ukb_only", "UkbOnly"), ("mimic_only", "MimicOnly"), ("sft_alld", "Alld")): put(f"fc{nm}RuleRight{s_}", J[f"B|rule_split|{a}"][k_][0]); put(f"fc{nm}RuleWrong{s_}", J[f"B|rule_split|{a}"][k_][1])
    for a, nm in (("sft_mean", "SftSeven"), ("ukb_only", "UkbOnly"), ("mimic_only", "MimicOnly"), ("sft_alld", "Alld")): ci(f"fcGainOverRule{nm}{s_}", J[f"B|{a}-rule"][k_])
    for a, nm in (("sft_mean", "Seven"), ("ukb_only", "UkbOnly"), ("mimic_only", "MimicOnly")): ci(f"fcGainRuleWrong{nm}{s_}", J[f"B|rulewrong|{a}-base"][k_])
    # the model's actual three-option answer on the same split (forced choice hides 'no clear difference' answers, which are always wrong on these questions)
    for a, nm in (("base", "BaseSeven"), ("sft_mean", "SftSeven"), ("ukb_only", "UkbOnly"), ("mimic_only", "MimicOnly")): put(f"three{nm}RuleRight{s_}", J[f"B|rule_3opt|{a}"][k_][0]); put(f"three{nm}RuleWrong{s_}", J[f"B|rule_3opt|{a}"][k_][1]); put(f"none{nm}RuleWrong{s_}", J[f"B|rule_3opt|{a}"][k_][2])
    for a, nm in (("sft_mean", "Seven"), ("ukb_only", "UkbOnly"), ("mimic_only", "MimicOnly")): ci(f"threeGainRuleWrong{nm}{s_}", J[f"B|rulewrong3|{a}-base"][k_])
put("divRuleAll", J["D|rule"]["UKB all"]); put("divRuleW", J["D|rule"]["UKB W"])
# pair-balanced accuracy (d25_within_pair.py): over the pairs of targets (two-target form) or pairs of entities (two-entity form) on which the test set holds both answers,
# the mean accuracy on the two canonical-winner classes. Exactly 50 for a fixed semantic choice per group, independent of the varying entity/target and option order.
WP = json.load(open(DS + "out/within_pair.json")); _WS = (("UkbW", "UKB one-entity"), ("UkbX", "UKB two-entity"), ("MimW", "MIMIC one-entity"), ("MimX", "MIMIC two-entity"))
POS = json.load(open(DS + "out/position_reference.json"))["sets"]
for s_, k_ in _WS:
    assert POS[k_]["canonical_first"] == POS[k_]["canonical_second"] == 50.0
    put(f"cellAlwaysFirst{s_}", POS[k_]["always_first"])
    put(f"cellPairs{s_}N", WP["sets"][k_]["mixed_pairs"], 0); put(f"cellQuestions{s_}N", WP["sets"][k_]["mixed_questions"], 0)
    for a, nm in (("base", "BaseSeven"), ("sft*", "SftSeven"), ("sft_s0", "SftSevenSeedZero"), ("sft_s1", "SftSevenSeedOne"), ("ukb_only", "UkbOnly"), ("mimic_only", "MimicOnly"), ("base14", "BaseFourteen"), ("sft14", "SftFourteen"), ("base_q3", "BaseQthree"), ("sft_q3", "SftQthree")):
        put(f"cell{nm}{s_}", WP["bal"][f"{k_}|{a}"][0]); put(f"cellThree{nm}{s_}", WP["bal3"][f"{k_}|{a}"])
    for a, b, nm in (("sft*", "base", "Seven"), ("ukb_only", "base", "UkbOnly"), ("mimic_only", "base", "MimicOnly"), ("sft14", "base14", "Fourteen"), ("sft_q3", "base_q3", "Qthree")):
        ci(f"cellGain{nm}{s_}", WP["diff"][f"{k_}|{a}-{b}"]); ci(f"cellThreeGain{nm}{s_}", WP["diff3"][f"{k_}|{a}-{b}"])
put("cellSeedHalfGapMax", max(abs(N[f"cellSftSevenSeedZero{s_}"] - N[f"cellSftSevenSeedOne{s_}"]) / 2 for s_, _ in _WS))       # Table 2: each seed within this of the mean
put("cellBaseMin", min(N[f"cellBaseSeven{s_}"] for s_, _ in _WS)); put("cellBaseMax", max(N[f"cellBaseSeven{s_}"] for s_, _ in _WS)); put("cellSftMin", min(N[f"cellSftSeven{s_}"] for s_, _ in _WS)); put("cellSftMax", max(N[f"cellSftSeven{s_}"] for s_, _ in _WS))
# the question-variety experiment on the pair-balanced score (UK Biobank). 'plain' = forced-choice accuracy on all directional questions of the same form.
for s_, k_ in (("UkbW", "UKB one-entity"), ("UkbX", "UKB two-entity")):
    V_ = WP["variety"][k_]
    for g, nm in (("base", "Base"), ("one", "One"), ("two", "Two"), ("three", "Three"), ("seven", "Seven"), ("n450", "Nsmall"), ("n900", "Nmid"), ("n3600", "Nlarge"), ("onebig", "OneBig")): put(f"cellDiv{nm}{s_}", V_["bal"][g]); put(f"plainDiv{nm}{s_}", V_["acc"][g])
    for k, nm in (("seven-one", "SevenVsOne"), ("three-one", "ThreeVsOne"), ("two-one", "TwoVsOne"), ("n3600-n450", "Volume"), ("one-base", "OneVsBase"), ("seven-base", "SevenVsBase"), ("onebig-n450", "OneBigVsNsmall")): ci(f"cellDivGain{nm}{s_}", V_["diff"][k]); N[f"plainDivGain{nm}{s_}"] = round(V_["acc_diff"][k], 1)
    for f, nm in (("C2D", "CtoD"), ("C2B", "CtoB")):
        if f in V_["family"]:
            d_ = V_["family"][f]; put(f"cellFam{nm}Pairs{s_}N", d_["pairs"], 0); put(f"cellFam{nm}Questions{s_}N", d_["questions"], 0); put(f"cellFam{nm}Base{s_}", d_["base"]); put(f"cellFam{nm}Practised{s_}", d_["practised"]); put(f"cellFam{nm}UnpractisedMin{s_}", min(d_["unpractised"])); put(f"cellFam{nm}UnpractisedMax{s_}", max(d_["unpractised"])); put(f"cellFam{nm}Seven{s_}", d_["seven"])
put("cellDivOneRunsN", WP["variety_runs"]["one"], 0); put("cellDivSevenRunsN", WP["variety_runs"]["seven"], 0)
# statements made in words about variety on this score
assert all(N[f"cellDivGainSevenVsOne{s_}Lo"] < 0 < N[f"cellDivGainSevenVsOne{s_}Hi"] for s_ in ("UkbW", "UkbX")), "text: on the pair-balanced score seven families are not distinguishable from one"
assert all(N[f"cellFamCtoBPractised{s_}"] > max(N[f"cellFamCtoBUnpractisedMax{s_}"], N[f"cellFamCtoBSeven{s_}"]) and N[f"cellFamCtoBUnpractisedMax{s_}"] < N[f"cellFamCtoBPractised{s_}"] - 5 for s_ in ("UkbW", "UkbX")), "text: knowledge of C2B pairs follows C2B training and its number of questions"
assert all(N[f"plainDivGainSevenVsOne{s_}"] > 0 for s_ in ("UkbW", "UkbX")) and all(N[f"cellDivGainOneVsBase{s_}Lo"] > 0 for s_ in ("UkbW", "UkbX")), "text: plain accuracy is higher with seven families; one family already raises the pair-balanced score"
# counter-rule experiment (t15_build_rule.py, d24_rule_split.py --json): the share of training questions whose answer goes against the target rule, at a fixed budget and composition
RR = json.load(open(DS + "out/rule_runs.json")); _h = RR["head"]
for arm, nm, pat in (("ctl", "Ctl", "div_K7_all*"), ("half", "Half", "div_RB*"), ("most", "Most", "div_RX*")):
    A = RR["arms"][arm]; put(f"ctr{nm}Share", A["share"]); put(f"ctr{nm}RunsN", len(A["runs"]), 0); put(f"ctr{nm}CounterN", A["counter"], 0); put(f"ctr{nm}DirectionalN", A["directional"], 0)
    for key, col in (("UkbW", "UKB 1-ent"), ("RuleRight", "rule ok"), ("RuleWrong", "rule wrong"), ("UkbX", "UKB 2-ent"), ("ThreeRight", "3opt ok"), ("ThreeWrong", "3opt wrong"), ("NoneWrong", "none|wrong")):
        i = _h.index(col); put(f"ctr{nm}{key}", A["mean"][i]); put(f"ctr{nm}{key}Min", min(v[i] for v in A["values"])); put(f"ctr{nm}{key}Max", max(v[i] for v in A["values"]))
    put(f"ctr{nm}Cell", WP["bal"][f"UKB one-entity|{pat}"][0]); put(f"ctr{nm}CellX", WP["bal"][f"UKB two-entity|{pat}"][0]); assert WP["nruns"][pat] == len(A["runs"]), (pat, WP["nruns"][pat], len(A["runs"]))
# statements made in words in the paper and on the site; fail here if the numbers stop supporting them
assert all(N[f"cellGainSeven{s_}Lo"] > 0 for s_, _ in _WS), "text: the interval of every pair-balanced gain excludes zero"
assert N["ctrCtlRuleWrong"] < N["ctrHalfRuleWrong"] < N["ctrMostRuleWrong"] and N["ctrCtlRuleRight"] > N["ctrHalfRuleRight"] > N["ctrMostRuleRight"], "text: rule-wrong accuracy rises and rule-right accuracy falls with the counter-rule share"
assert max(N[f"ctr{nm}UkbX"] for nm in ("Ctl", "Half", "Most")) - min(N[f"ctr{nm}UkbX"] for nm in ("Ctl", "Half", "Most")) <= 2.0, "text: two-entity accuracy is where it was"
assert N["ctrCtlRuleWrongMax"] < min(N["ctrHalfRuleWrongMin"], N["ctrMostRuleWrongMin"]), "site: every run with a raised share is above every control run on the rule-wrong questions"
put("ctrRaisedRuleWrongMin", min(N["ctrHalfRuleWrongMin"], N["ctrMostRuleWrongMin"])); put("ctrRaisedRuleWrongMax", max(N["ctrHalfRuleWrongMax"], N["ctrMostRuleWrongMax"]))
put("ctrRaisedRunsN", N["ctrHalfRunsN"] + N["ctrMostRunsN"], 0)
N["ctrHalfMostOverlap"] = int(N["ctrHalfRuleWrongMax"] >= N["ctrMostRuleWrongMin"]); assert N["ctrHalfMostOverlap"] == 1, "site and paper say the single runs of the two raised shares overlap; reword if they no longer do"
assert N["cellThreeGainSevenUkbWLo"] < 0 and N["cellThreeGainSevenUkbXLo"] < 0 and N["cellThreeGainSevenMimWLo"] > 0 and N["cellThreeGainSevenMimXLo"] > 0, "text: three-option pair-balanced gain: UK Biobank intervals include zero, MIMIC intervals do not"
assert N["ctrCtlThreeWrong"] < N["ctrHalfThreeWrong"] < N["ctrMostThreeWrong"], "site: the actual three-option answer on rule-wrong questions rises with the counter-rule share"
assert N["ctrMostUkbW"] < N["ctrCtlUkbW"], "site: the total over one-entity questions goes down"
assert abs(N["ctrMostRuleRight"] - N["ctrMostRuleWrong"]) <= 3.0, "site: at the highest share the model scores about the same where the rule is right and wrong"
put("ctrBudgetN", len(json.load(open(DS + "train/K7_all.json"))), 0); assert all(len(json.load(open(DS + f"train/{f}.json"))) == N["ctrBudgetN"] for f in ("RB_s0", "RX_s0"))
ci("ctrCellGainHalf", WP["diff"]["UKB one-entity|div_RB*-div_K7_all*"]); ci("ctrCellGainMost", WP["diff"]["UKB one-entity|div_RX*-div_K7_all*"]); ci("ctrCellXGainMost", WP["diff"]["UKB two-entity|div_RX*-div_K7_all*"])
assert N["ctrCellGainHalfLo"] > 0 and N["ctrCellGainMostLo"] > 0 and abs(N["ctrHalfCell"] - N["ctrMostCell"]) <= 2.0, "text: both raised shares gain on the pair-balanced score, by about the same amount"
# ---------- 1c. contrast pairs (d26_examples.py): the same question about two unseen entities whose verified answers are opposite. 'Both right' is 0 for every answer
# choosing the same semantic member throughout a group independently of entity/target and option order, and 25 for a coin between the directions.
CE = json.load(open(DS + "out/contrast_examples.json"))
for s_, k_ in _WS:
    A_, B_ = CE["A"][k_], CE["B"][k_]["pairs"]; put(f"ctpGroups{s_}N", A_["groups"], 0); put(f"ctpPairs{s_}N", A_["pairs"], 0)
    for tag, nm in (("three", ""), ("fc", "Fc")):
        put(f"ctp{nm}Base{s_}", A_[tag]["base"]); put(f"ctp{nm}Sft{s_}", A_[tag]["s0"]); put(f"ctp{nm}SftB{s_}", A_[tag]["s1"]); ci(f"ctp{nm}Gain{s_}", [A_[tag]["gain"], A_[tag]["lo"], A_[tag]["hi"]])
    put(f"ctpOther{s_}", A_["other_cohort"]["three"]); put(f"ctpFcOther{s_}", A_["other_cohort"]["fc"])
    for a, b in (("Won", "gained"), ("Lost", "lost"), ("Kept", "kept"), ("Never", "never")): put(f"ctp{a}{s_}N", B_.get(b, 0), 0)
    put(f"ctpNotAfter{s_}N", B_.get("never", 0) + B_.get("lost", 0), 0); assert sum(B_.values()) == A_["pairs"], k_
    assert N[f"ctpWon{s_}N"] > N[f"ctpLost{s_}N"] and N[f"ctpFcGain{s_}Lo"] > 0 and N[f"ctpOther{s_}"] > N[f"ctpBase{s_}"] and N[f"ctpFcOther{s_}"] > N[f"ctpFcBase{s_}"], "text: more pairs won than lost, forced-choice gain excludes zero, other-cohort model above untrained (" + k_ + ")"
assert all(N[f"ctpGain{s_}Lo"] > 0 for s_ in ("UkbW", "UkbX", "MimW", "MimX")), "text: three-option contrast-pair intervals exclude zero; UKB two-entity lower endpoint is close to zero"
assert 2 * N["ctpNotAfterUkbWN"] > N["ctpPairsUkbWN"], "text: more than half of the UK Biobank one-entity contrast pairs are not both right after training"
# ---------- 1d. from 'continued pretraining' to 'supervised fine-tuning' one property at a time (why_cpt/a31_format.py); every arm is tested the same way
FL = json.load(open(W + "cpt_focus_v1/why_cpt/a31_format.json")); _FA = {"Base": "untrained", "Cpt": "CPT: single-effect statements", "Xthree": "X3: comparisons as sentences, all tokens", "Fzero": "F0: options listed, answer in words, all tokens", "Fone": "F1: question+options+letter, text, all tokens",
                                                                    "Ftwo": "F2: same text, loss on the letter", "Fthree": "F3: chat template, all tokens", "Sft": "SFT: chat template, loss on the letter"}
_FF = (("UkbW", "ukb__test__within"), ("UkbX", "ukb__test__cross"), ("MimW", "mimic__test__within"), ("MimX", "mimic__test__cross"))
for nm, a in _FA.items():
    R_ = FL["res"][a]; put(f"lad{nm}RunsN", R_["runs"], 0)
    for s_, f in _FF:
        put(f"lad{nm}{s_}", R_[f]["acc"]); put(f"ladCell{nm}{s_}", R_[f]["bal"]); put(f"ladDir{nm}{s_}", R_[f]["dir"])
        if s_.startswith("Ukb"): put(f"ladNone{nm}{s_}", R_[f]["none"]); put(f"ladSays{nm}{s_}", R_[f]["says"])
        if nm != "Sft":
            for what, w_ in (("acc", "Acc"), ("dir", "Dir"), ("bal", "Cell")): ci(f"lad{w_}Gain{nm}{s_}", FL["diff"][f"{a}|{f}|{what}"])
_uw = [x for x in json.load(open(DS + "suite.json")) if x["set"] == "ukb_test_within"]; put("ladAlwaysNoneUkbW", 100 * np.mean([x["gold"] == 2 for x in _uw]))
assert N["ladDirGainFoneUkbWLo"] < 0 < N["ladDirGainFoneUkbWHi"] and N["ladAccGainFoneUkbWHi"] < 0 and N["ladNoneFoneUkbW"] < N["ladNoneSftUkbW"], "text: question-answer text with the loss on every token matches SFT in direction and loses three-option accuracy through fewer 'no difference' answers"
assert N["ladAccGainFthreeUkbWLo"] < 0 < N["ladAccGainFthreeUkbWHi"] and N["ladAccGainCptUkbWHi"] < -15 and N["ladDirGainXthreeUkbWHi"] < -10 and N["ladNoneXthreeUkbW"] < 1 and N["ladXthreeMimW"] < N["ladBaseMimW"], "text: chat template with full loss = SFT; statements and option-free sentences far below; X3 never answers 'no difference' and is below untrained on MIMIC"
assert all(N[f"lad{nm}RunsN"] == 1 for nm in ("Xthree", "Fzero", "Fone", "Ftwo", "Fthree")), "text: one run each"
# F0 (options listed, answer in words, no letter) separates 'candidates listed' from 'letter': listing the candidates carries most of the direction gap X3 -> F1
_ob = [abs(N[f"ladDirBase{s_}"] - N[f"fcBaseSeven{s_}"]) for s_, _ in _FF]; _os = [abs(N[f"ladDirSft{s_}"] - (N[f"fcSftSevenSeedZero{s_}"] + N[f"fcSftSevenSeedOne{s_}"]) / 2) for s_, _ in _FF]
put("fcOrderBaseMax", max(_ob)); put("fcOrderSftMax", max(_os))
_bk = ("SftSeven", "SftFourteen", "SftQthree"); put("fcSftBackboneSpreadMax", max(max(N[f"fc{m}{s_}"] for m in _bk) - min(N[f"fc{m}{s_}"] for m in _bk) for s_, _ in SETS)); put("fcBaseBackboneMin", min(N[f"fc{m.replace('Sft', 'Base')}{s_}"] for m in _bk for s_, _ in SETS)); put("fcBaseBackboneMax", max(N[f"fc{m.replace('Sft', 'Base')}{s_}"] for m in _bk for s_, _ in SETS))
put("fcSeedHalfGapMax", max(abs(N[f"fcSftSevenSeedZero{s_}"] - N[f"fcSftSevenSeedOne{s_}"]) / 2 for s_, _ in SETS))       # Table 1: each seed is within this of the two-seed mean     # 2026-12-08: main forced choice reads the original option order (d10_eval stores one); the ladder (a31) pools both orders on the same questions
put("ladDirFzeroMinusXthreeUkbW", N["ladDirFzeroUkbW"] - N["ladDirXthreeUkbW"]); put("ladDirFoneMinusFzeroUkbW", N["ladDirFoneUkbW"] - N["ladDirFzeroUkbW"])
assert N["ladDirFzeroMinusXthreeUkbW"] > 10 and N["ladDirFzeroMinusXthreeUkbW"] > 3 * N["ladDirFoneMinusFzeroUkbW"] and N["ladNoneXthreeUkbW"] < N["ladNoneFzeroUkbW"] < N["ladNoneFoneUkbW"] and N["ladFzeroMimW"] > N["ladBaseMimW"], "text: listing the candidates gives most of the direction gain; its 'no difference' accuracy lies between X3 and F1; above untrained on MIMIC"   # 2026-12-12 (audit S3): with clusters resampled and both SFT seeds, F0 is no longer detectably below SFT in direction (interval includes 0); the text never claimed it, the check is dropped
# ---------- 1e. transfer between question types (d27_transfer.py): gain over the untrained model in forced choice, both forms pooled by question count
TR = json.load(open(DS + "out/transfer.json")); _TF = {"C2D": "CtoD", "C2B": "CtoB", "B2C": "BtoC", "R2B": "RtoB", "G2B": "GtoB", "G2D": "GtoD", "G2C": "GtoC"}
for f, nm in _TF.items():
    put(f"trfQuestions{nm}N", TR["n"][f + "|row"] + TR["n"][f + "|col"], 0)
    for g, v in TR["same_vs_other"][f].items(): ci(f"trfGain{nm}From{_TF[g]}", TR["ci"][f"gain|{g}|{f}"]); assert abs(v - TR["ci"][f"gain|{g}|{f}"][0]) < 1e-6, (f, g)
for a, nm in (("row operator only", "RowOnly"), ("col operator only", "ColOnly"), ("single-cell only", "Single"), ("all 7 x both operators", "All")): put(f"trfGainOp{nm}Row", TR["operator"][a][0]); put(f"trfGainOp{nm}Col", TR["operator"][a][1])
put("countSftJointN", len(json.load(open(W + "data/sft_joint.json"))), 0); put("countEffOnlyN", json.load(open(DS + "train/manifest.json"))["F_E"]["n"], 0)
assert json.load(open(W + "cpt_focus_v1/why_cpt/runs/F1_text_qa_all/run_config.json"))["rows"] == N["countSftJointN"], "text: the format arms use the SFT questions"
_tr = TR["runs"]; assert _tr["C2D only"] == _tr["C2B only"] == _tr["B2C only"] and _tr["row operator only"] == _tr["col operator only"] == _tr["single-cell only"], "text: runs per training set"
put("trfSingleTypeRunsN", _tr["C2D only"], 0); put("trfOpRunsN", _tr["row operator only"], 0); put("trfAllRunsN", _tr["all 7 x both operators"], 0)
for nm in ("CtoD", "CtoB", "BtoC"): assert N[f"trfGain{nm}From{nm}"] == max(N[f"trfGain{nm}From{g}"] for g in ("CtoD", "CtoB", "BtoC")), "text: training on the same cell type gives the largest gain (" + nm + ")"
assert max(N["trfGainCtoBFromCtoD"], N["trfGainCtoBFromBtoC"]) < 1 and min(N["trfGainCtoDFromCtoB"], N["trfGainBtoCFromCtoB"]) > 15, "text: condition->measurement lifts the other two disease types, nothing else lifts it"
for f in ("C2D", "C2B", "B2C"): ci("trfOwn" + _TF[f], TR["ci"]["own|" + f]); assert N["trfOwn" + _TF[f] + "Lo"] > 0, "text: training on the same family exceeds every other single family, interval excludes zero (" + f + ")"
assert all(N[k + "Lo"] < 0 < N[k + "Hi"] for k in ("trfGainCtoBFromCtoD", "trfGainCtoBFromBtoC")) and min(N["trfGainCtoDFromCtoBLo"], N["trfGainBtoCFromCtoBLo"]) > 0, "text: C2B lifts the other two disease families (intervals exclude zero) and is lifted by neither (intervals include zero)"
assert max(N["trfGainGtoDFromBtoCHi"], N["trfGainGtoCFromBtoCHi"]) < 0 and all(N[k] < 0 and N[k + "Lo"] < 0 < N[k + "Hi"] for k in ("trfGainRtoBFromCtoB", "trfGainRtoBFromBtoC")), "text: variant->condition falls under B2C training (intervals exclude zero); drug point estimates negative with intervals including zero"
for h, nm in (("names", "Names"), ("max", "Max"), ("mean", "Mean")): ci("trfMae" + nm, TR["ci"]["mae|" + h])
ci("trfMaeGainMaxVsNames", TR["ci"]["mae|max-names"]); ci("trfMaeGainMaxVsMean", TR["ci"]["mae|max-mean"]); put("trfHeldCellsN", sum(len(v) for v in TR["held"].values()), 0); put("trfHeldSetsN", len(TR["held"]), 0)
assert N["trfMaeGainMaxVsNamesHi"] < 0 and N["trfMaeGainMaxVsMeanLo"] < 0 < N["trfMaeGainMaxVsMeanHi"], "text: the transfer matrix predicts held-out training sets better than family names; max and mean do not differ"
assert N["trfGainOpRowOnlyRow"] > N["trfGainOpRowOnlyCol"] > 5 and N["trfGainOpColOnlyCol"] > 5 and N["trfGainOpColOnlyRow"] > 5 and N["trfGainOpSingleCol"] < N["trfGainOpColOnlyCol"], "text: operators transfer in part"
# ---------- 2. three-option accuracy, general QA, confidence
S = json.load(open(DS + "suite.json")); ID = {x["id"]: x for x in S}
def load(a): d = json.load(open(DS + f"out/{a}.json")); return dict(zip(d["ids"], d["pred"])), dict(zip(d["ids"], d["s0"]))
def acc(P, f): q = [x for x in S if f(x) and x["id"] in P]; return 100 * np.mean([P[x["id"]] == x["gold"] for x in q])
_P, _S0 = load("base"); _d = []
for _f in ("ukb_test", "mimic_test"):
    _q = [x for x in S if x["set"].startswith(_f) and x["gold"] != 2 and x["id"] in _P and _P[x["id"]] != 2]; _d.append(abs(100 * np.mean([_P[x["id"]] == x["gold"] for x in _q]) - 100 * np.mean([int(np.argmax(_S0[x["id"]][:2])) == x["gold"] for x in _q])))
put("fcOrderCheckMax", max(_d))
TH = [("UkbW", lambda x: x["set"] == "ukb_test_within"), ("UkbX", lambda x: x["set"] == "ukb_test_cross"), ("MimW", lambda x: x["set"] == "mimic_test_within"), ("MimX", lambda x: x["set"] == "mimic_test_cross"), ("Sub", lambda x: x["set"] == "sub_test"),
      ("Vfour", lambda x: x["set"] in ("v4", "v4b") and x["meta"]["entity_status"] == "heldout"), ("Vthree", lambda x: x["set"] == "v3" and x["meta"].get("entity_status") == "heldout"), ("MedQA", lambda x: x["set"] == "medqa"), ("MedMCQA", lambda x: x["set"] == "medmcqa"), ("PubMedQA", lambda x: x["set"] == "pubmedqa")]
for a, nm in (("base", "BaseSeven"), ("sft_s0", "SftSeven"), ("sft_all", "SftSevenAll"), ("sft_alld", "Alld"), ("base14", "BaseFourteen"), ("sft14", "SftFourteen"), ("base_q3", "BaseQthree"), ("sft_q3", "SftQthree")):
    P, _ = load(a)
    for k, f in TH: put(f"three{nm}{k}", acc(P, f))
_P1, _ = load("sft_s1")      # 2026-12-08: the main 7B model is the mean of seeds 0 and 1
for k, f in TH: put(f"threeSftSevenSeedZero{k}", N[f"threeSftSeven{k}"]); put(f"threeSftSeven{k}", (N[f"threeSftSevenSeedZero{k}"] + acc(_P1, f)) / 2)
U = [x for x in S if x["set"].startswith("ukb_test")]
for a, nm in (("base", "BaseSeven"), ("sft_s0", "SftSeven"), ("rl_v2", "LetterRl"), ("sft_hard", "LetterCtl")):
    P, _ = load(a); put(f"saysNone{nm}", 100 * np.mean([P[x["id"]] == 2 for x in U]))
put("saysNoneSftSeven", (N["saysNoneSftSeven"] + 100 * np.mean([_P1[x["id"]] == 2 for x in U])) / 2)
put("trueNoneUkb", 100 * np.mean([x["gold"] == 2 for x in U]))
for k, f in TH[:4]:     # 2026-12-08 review W2: three-option table, references per set and 'no clear difference' rates
    _q = [x for x in S if f(x)]; put(f"threeAlwaysNone{k}", 100 * np.mean([x["gold"] == 2 for x in _q]))
    for a, nm in (("base", "BaseSeven"), ("sft_s0", "SftSeven"), ("sft_s1", "SftSevenSeedOne")): P, _ = load(a); _q2 = [x for x in _q if x["id"] in P]; put(f"says{nm}{k}", 100 * np.mean([P[x["id"]] == 2 for x in _q2]))
    put(f"saysSftSeven{k}", (N[f"saysSftSeven{k}"] + N[f"saysSftSevenSeedOne{k}"]) / 2)
for a, nm in (("base", "BaseSeven"), ("sft_s0", "SftSeven")): put(f"confAuc{nm}", J[f"E|{a}"][0][1], 2); put(f"confTop{nm}", J[f"E|{a}"][0][2]); put(f"confTopMimic{nm}", J[f"E|{a}"][1][2])
# ---------- 3. question variety (forced choice, UK Biobank, all unseen)
for a in ("base", "div_K1_C2D", "div_K1_C2B", "div_K1_B2C", "div_K1_C2D_big", "div_K1_B2C_big", "div_K2_C2D_C2B", "div_K2_C2D_B2C", "div_K2_C2B_B2C", "div_K3_dis", "div_N450", "div_N900", "div_K7_all", "div_N3600", "div_E15", "div_E40s", "div_E93s", "div_F_W", "div_F_X", "div_F_WX", "div_F_WXE", "div_F_E", "act_easy", "act_rand", "act_unc"):
    d = J["D|" + a]; nm = "div" + re.sub(r"[^A-Za-z]", "", a.replace("div_", "").replace("K1", "One").replace("K2", "Two").replace("K3", "Three").replace("K7", "Seven").replace("N450", "Nsmall").replace("N900", "Nmid").replace("N3600", "Nlarge").replace("E15", "Efew").replace("E40s", "Emid").replace("E93s", "Eall")); put(nm, d["UKB all"]); put(nm + "Runs", d["runs"], 0)
    for f in ("C2D", "C2B", "B2C"): put(nm + f.replace("2", "to"), d[f])
    if d["runs"] > 1: put(nm + "Min", min(d["all_runs"])); put(nm + "Max", max(d["all_runs"]))
put("divOneFamilyMean", np.mean([J["D|div_K1_" + f]["UKB all"] for f in ("C2D", "C2B", "B2C")])); put("divTwoFamilyMean", np.mean([J["D|div_K2_" + f]["UKB all"] for f in ("C2D_C2B", "C2D_B2C", "C2B_B2C")]))
# a disease family that was / was not among the training families of the one- and two-family models (means over runs), and the spread between runs of one setting
_pr, _un, _gn = [], [], []
for a in ("K1_C2D", "K1_C2B", "K1_B2C", "K2_C2D_C2B", "K2_C2D_B2C", "K2_C2B_B2C"):
    for f in ("C2D", "C2B", "B2C"): v = J["D|div_" + a][f]; (_pr if f in a.split("_")[1:] else _un).append(v); _gn += [] if f in a.split("_")[1:] else [v - J["D|base"][f]]
put("divPractisedMin", min(_pr)); put("divPractisedMax", max(_pr)); put("divUnpractisedMin", min(_un)); put("divUnpractisedMax", max(_un)); put("divUnpractisedGainMin", min(_gn)); put("divUnpractisedGainMax", max(_gn)); put("divUnpractisedGainMean", np.mean(_gn))
put("divUnpractisedCtoBMin", min(J["D|div_" + a]["C2B"] for a in ("K1_C2D", "K1_B2C", "K2_C2D_B2C"))); put("divUnpractisedCtoBMax", max(J["D|div_" + a]["C2B"] for a in ("K1_C2D", "K1_B2C", "K2_C2D_B2C")))
_rg = [max(J[k]["all_runs"]) - min(J[k]["all_runs"]) for k in J if k.startswith("D|div_") and J[k].get("runs", 1) >= 3]; put("divRunSpreadMax", max(_rg)); put("divRunSpreadMedian", float(np.median(_rg))); put("divRunSpreadN", len(_rg), 0)
# ---------- 4. single-effect questions
E = [x for x in json.load(open(DS + "suite_eff.json")) if x["set"] == "eff_test"]; REF = json.load(open(DS + "out/eff_refs.json")); eg = np.array([x["gold"] for x in E]); efam = np.array([x["meta"]["family"] for x in E])
put("effN", len(E), 0); put("effRefTarget", 100 * np.mean([REF[x["id"]]["target"] == x["gold"] for x in E])); put("effRefFamily", 100 * np.mean([REF[x["id"]]["family"] == x["gold"] for x in E]))
def _eff(a): d = json.load(open(DS + f"out/eff_{a}.json")); return dict(zip(d["ids"], d["pred"])), dict(zip(d["ids"], d["s0"]))
def _effruns(a): return [b for b in (a, a + "_r1", a + "_r2") if os.path.exists(DS + f"out/eff_{b}.json")]
for a, nm in (("base", "Base"), ("div_F_WX", "CmpOnly"), ("div_F_E", "EffOnly"), ("div_F_WXE", "Mixed"), ("sft_s0", "SftSeven"), ("sft_all", "SftSevenAll"), ("sft_alld", "Alld")):   # an arm with replicate runs (_r1, _r2) is reported as the mean over its runs
    R_ = [_eff(b) for b in _effruns(a)]; oks = [np.array([P[x["id"]] for x in E]) == eg for P, _ in R_]; put(f"eff{nm}", np.mean([100 * ok.mean() for ok in oks])); put(f"eff{nm}Runs", len(R_), 0)
    for f, k in (("C2D", "Size"), ("C2B", "Sign")): put(f"eff{nm}{k}", np.mean([100 * ok[efam == f].mean() for ok in oks])); m = (efam == f) & (eg != 2); put(f"eff{nm}{k}Fc", np.mean([100 * np.mean([int(np.argmax(Sc[x["id"]][:2])) == x["gold"] for x, t in zip(E, m) if t]) for _, Sc in R_]))
_cmp = [b for a in ("div_F_WX", "div_K7_all") for b in _effruns(a)]; _acc = [100 * np.mean(np.array([_eff(b)[0][x["id"]] for x in E]) == eg) for b in _cmp]; _c = [100 * np.mean(np.array([_eff(b)[0][x["id"]] for x in E]) == 2) for b in _cmp]
put("effCmpAnyRunsN", len(_cmp), 0); put("effCmpAnyMin", min(_acc)); put("effCmpAnyMax", max(_acc)); put("effCmpAnyShareCMin", min(_c)); put("effCmpAnyShareCMax", max(_c)); put("effTrueShareC", 100 * np.mean(eg == 2)); put("effBaseShareC", 100 * np.mean(np.array([_eff("base")[0][x["id"]] for x in E]) == 2))
put("effRefTargetSignFc", 100 * np.mean([float(REF[x["id"]]["target"] == x["gold"]) if REF[x["id"]]["target"] != 2 else 0.5 for x in E if x["meta"]["family"] == "C2B" and x["gold"] != 2]))
# ---------- 5. numbers, lists, comparisons answered from two numbers
def boot(cl, v, n=4000):
    cl = [list(dict.fromkeys(cs)) for cs in cl]  # one multiplicity per distinct entity cluster
    nm = sorted({c for cs in cl for c in cs}); ix = {c: k for k, c in enumerate(nm)}; K = max(len(c) for c in cl); M = np.full((len(cl), K), len(nm))
    for r, cs in enumerate(cl): M[r, :len(cs)] = [ix[c] for c in cs]
    rng = np.random.default_rng(0); out = []
    for _ in range(n):
        m = np.append(np.bincount(rng.integers(0, len(nm), len(nm)), minlength=len(nm)), 1); w = m[M].prod(1).astype(float)
        if w.sum(): out.append((w * v).sum() / w.sum())
    return float(v.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
num = json.load(open(GZ + "num_test.json")); lst = json.load(open(GZ + "list_test.json")); G = lambda a, d="out": json.load(open(GZ + f"{d}/{a}.json"))
put("numN", len(num), 0); put("listN", len(lst), 0); put("numRef", np.mean([100 * max(0.0, 1 - abs(r["typical"] - r["gold"]) / C.TOL[r["fam"]]) for r in num])); put("listRef", 100 * np.mean([sum(r["gains"][i] for i in r["typical_pick"]) / sum(r["gains"][i] for i in r["best"]) for r in lst]))
def nscore(R): return np.array([100 * (C.score_num(R["replies"][r["id"]], r["gold"], r["fam"], r["scale"]) or 0.0) for r in num])
def ncorr(R):
    p = [(C.parse_num(R["replies"][r["id"]], r["scale"]), r["gold"]) for r in num]; p = [x for x in p if x[0] is not None]; return float(np.corrcoef([x[0] for x in p], [x[1] for x in p])[0, 1])
for a, nm in (("base", "Base"), ("sft", "SftHalf"), ("sft_all2", "SftAll"), ("alld", "Alld")):
    R = G(a); put(f"num{nm}", nscore(R).mean()); put(f"numCorr{nm}", ncorr(R), 2); put(f"list{nm}", np.mean([100 * (C.score_list(R["replies"][r["id"]], r["gains"], r["best"]) or 0.0) for r in lst]))
    for f, k in (("within", "W"), ("cross", "X")): put(f"drv{nm}{k}", 100 * np.mean([d["ok"] for d in R["derived"] if d["form"] == f]))
d0 = G("sft_all2")["derived"]; put("drvRefW", 100 * np.mean([d["typical_ok"] for d in d0 if d["form"] == "within"])); put("drvNW", sum(d["form"] == "within" for d in d0), 0); put("drvNX", sum(d["form"] == "cross" for d in d0), 0)
ids = {f: [f"ukb|test|{f}|{d['qid']}" for d in d0 if d["form"] == f] for f in ("within", "cross")}; gold = {f: [d["gold"] for d in d0 if d["form"] == f] for f in ("within", "cross")}
for a, nm in (("sft_s0", "LetterSeven"), ("div_N900", "LetterNmid"), ("div_K7_all", "LetterSevenFam")):
    _, Sc = load(a)
    for f, k in (("within", "W"), ("cross", "X")): put(f"drv{nm}{k}", 100 * np.mean([int(np.argmax(Sc[i][:2])) == g for i, g in zip(ids[f], gold[f])]))
# ---------- 6. RL: ordering refinement on top of the strongest supervised number model (paired, seed-averaged)
# 2026-12-12 (audit R01 / R04 / T1-T3): the redo grid replaces the earlier runs. Every arm trains a NEW rank-32 adapter on the merged supervised start for 50 steps at 2e-5 with the same
# schedule and seed; the reward tolerance is stated on every row (graded/num_all3.json); the permuted control moves the whole reward payload. Seeds pair one to one (0, 1, 2).
RL = ["fx_rl_s0", "fx_rl_s1", "fx_rl_s2"]; SU = ["fx_sup_s0", "fx_sup_s1", "fx_sup_s2"]; put("rlRunsN", len(RL), 0); put("rlSupRunsN", len(SU), 0)
for d_, tag in (("out", "Test"), ("out_val", "Val")):
    R = {a: G(a, d_)["derived"] for a in RL + SU + ["sft_all2"]}; base_ = R["sft_all2"]; cl = [[d["cluster"]] + ([d["cluster_b"]] if d.get("cluster_b") else []) for d in base_]; ok = {a: np.array([100 * d["ok"] for d in R[a]]) for a in R}
    if tag == "Test":   # what RL changes: the share of pairs given the same number (a tie, scored one half), over all derived comparisons
        for nm_, names in (("Start", ["sft_all2"]), ("Sup", SU), ("Rl", RL)):
            for lab, v in (("Right", 100), ("Tie", 50), ("Wrong", 0)): put(f"rlShare{lab}{nm_}", 100 * np.mean([(ok[a] == v).mean() for a in names]))
        put("rlShareAllN", len(base_), 0)
    for f, k in (("within", "W"), ("cross", "X")):
        m = np.array([d["form"] == f for d in base_]); c = [x for x, t in zip(cl, m) if t]; rl = np.mean([ok[a] for a in RL], 0); su = np.mean([ok[a] for a in SU], 0)
        put(f"rlTop{tag}{k}Start", ok["sft_all2"][m].mean()); put(f"rlTop{tag}{k}Rl", rl[m].mean()); put(f"rlTop{tag}{k}Sup", su[m].mean()); put(f"rlTop{tag}{k}RlMin", min(ok[a][m].mean() for a in RL)); put(f"rlTop{tag}{k}RlMax", max(ok[a][m].mean() for a in RL)); put(f"rlTop{tag}{k}SupMin", min(ok[a][m].mean() for a in SU)); put(f"rlTop{tag}{k}SupMax", max(ok[a][m].mean() for a in SU))
        ci(f"rlTop{tag}{k}Diff", boot(c, (rl - su)[m]), 2); ci(f"rlTop{tag}{k}SupGain", boot(c, (su - ok["sft_all2"])[m]), 2)
        okS = {a: (ok[a] == 100) * 100.0 for a in ok}; rlS = np.mean([okS[a] for a in RL], 0); suS = np.mean([okS[a] for a in SU], 0)     # 2026-12-08 review W7: a tie counted as wrong instead of one half
        put(f"rlTop{tag}{k}StrictStart", okS["sft_all2"][m].mean()); put(f"rlTop{tag}{k}StrictSup", suS[m].mean()); put(f"rlTop{tag}{k}StrictRl", rlS[m].mean()); ci(f"rlTop{tag}{k}StrictDiff", boot(c, (rlS - suS)[m]), 2)
        for i, a in enumerate(RL): put(f"rlTop{tag}{k}Rl{'abcde'[i]}", ok[a][m].mean())
        for i, a in enumerate(SU): put(f"rlTop{tag}{k}Sup{'abcd'[i]}", ok[a][m].mean())
    trip = [("alld", "fx_alld_sup_s0", "fx_alld_rl_s0"), ("alld_s1", "fx_alld_sup_s1", "fx_alld_rl_s1"), ("alld_s2", "fx_alld_sup_s2", "fx_alld_rl_s2")]; A = {a: np.array([100 * d["ok"] for d in G(a, d_)["derived"]]) for t in trip for a in t}
    for f, k in (("within", "W"), ("cross", "X")):
        m = np.array([d["form"] == f for d in base_]); c = [x for x, t in zip(cl, m) if t]; ci(f"rlAlld{tag}{k}Diff", boot(c, np.mean([A[t[2]] - A[t[1]] for t in trip], 0)[m]), 2)
        put(f"rlAlld{tag}{k}Start", np.mean([A[t[0]][m].mean() for t in trip])); put(f"rlAlld{tag}{k}Sup", np.mean([A[t[1]][m].mean() for t in trip])); put(f"rlAlld{tag}{k}Rl", np.mean([A[t[2]][m].mean() for t in trip]))
# 6b. label control of the RL gain: the same RL from the same start on reward payloads permuted across entities inside family x target (graded/g23_reward_payload.py, 2026-12-12)
PERM = ["fx_perm_s0", "fx_perm_s1", "fx_perm_s2"]; PERM = [a for a in PERM if os.path.exists(GZ + f"out/{a}.json") and os.path.exists(GZ + f"out_val/{a}.json")]
if PERM:
    TRUE_MATCHED = RL      # 50 steps, LR 2e-5, seeds 0/1/2, exactly as the permuted-reward runs
    assert len(PERM) == len(TRUE_MATCHED) == 3, "matched reward-control comparison needs all three seeds"
    put("rlPermRunsN", len(PERM), 0)
    for d_, tag in (("out", "Test"), ("out_val", "Val")):
        R = {a: G(a, d_)["derived"] for a in RL + SU + PERM + ["sft_all2"]}; base_ = R["sft_all2"]; cl = [[d["cluster"]] + ([d["cluster_b"]] if d.get("cluster_b") else []) for d in base_]; ok = {a: np.array([100 * d["ok"] for d in R[a]]) for a in R}
        rl = np.mean([ok[a] for a in TRUE_MATCHED], 0); su = np.mean([ok[a] for a in SU], 0); pm = np.mean([ok[a] for a in PERM], 0)
        for f, k in (("within", "W"), ("cross", "X")):
            m = np.array([d["form"] == f for d in base_]); c = [x for x, t in zip(cl, m) if t]
            put(f"rlTop{tag}{k}Perm", pm[m].mean()); ci(f"rlTop{tag}{k}RlPermDiff", boot(c, (rl - pm)[m]), 2); ci(f"rlTop{tag}{k}PermSupDiff", boot(c, (pm - su)[m]), 2)
    ci("rlTopNumPermDiff", boot([[r["cluster"]] for r in num], np.mean([nscore(G(a)) for a in TRUE_MATCHED], 0) - np.mean([nscore(G(a)) for a in PERM], 0)), 2)
ncl = [[r["cluster"]] for r in num]; ci("rlTopNumDiff", boot(ncl, np.mean([nscore(G(a)) for a in RL], 0) - np.mean([nscore(G(a)) for a in SU], 0)), 2)
FXR = json.load(open(GZ + "out/fx_report.json"))        # graded/g36_fx_report.py: the same grid, paired by seed; the two computations must agree
for _g, _p in (("top", "rlTop"), ("alld", "rlAlld")):
    for _sp, _t in (("test", "Test"), ("val", "Val")):
        for _f, _k in (("within", "W"), ("cross", "X")):
            assert abs(FXR["diffs"][f"{_g}|{_sp}|{_f}|half"]["rl-sup"][0] - N[f"{_p}{_t}{_k}Diff"]) < 0.011, (_g, _sp, _f)
            if _g == "top": assert abs(FXR["diffs"][f"{_g}|{_sp}|{_f}|half"]["rl-perm"][0] - N[f"{_p}{_t}{_k}RlPermDiff"]) < 0.011, (_g, _sp, _f)
assert N["rlTopTestXPermSupDiffHi"] < 0 and N["rlTopValXPermSupDiffHi"] < 0 and N["rlTopTestWPermSupDiffLo"] < 0 < N["rlTopTestWPermSupDiffHi"] and N["rlTopTestWRlPermDiffLo"] > 0 and N["rlTopTestXRlPermDiffLo"] > 0, "text: permuted-reward RL is below the control on two-entity comparisons, not clearly on two-target ones; true rewards exceed permuted ones"
assert N["rlTopTestWDiffLo"] > 0 and N["rlTopValWDiffLo"] > 0 and N["rlTopNumDiffLo"] < 0 < N["rlTopNumDiffHi"], "text: RL orders two-target comparisons better than the matched control, with no clear gain in the number score"
assert all(FXR["receipts"][a]["data"] == "num_all3.json" for a in RL + SU) and all(FXR["receipts"][a]["data"].startswith("num_all3_entperm_s") for a in PERM), "the grid ran on the explicit reward payload"
for a, nm in (("rl2", "RlHalf"), ("rl2s1", "RlHalfSeedOne"), ("ctl2", "CtlHalf"), ("ctl2hi", "CtlHalfHi")): put(f"num{nm}", nscore(G(a)).mean())
ci("rlHalfVsAll", boot(ncl, nscore(G("rl2")) - nscore(G("sft_all2"))), 2)
ci("rlHalfVsCtl", boot(ncl, np.mean([nscore(G(a)) for a in ("rl2", "rl2s1")], 0) - nscore(G("ctl2hi"))), 2)       # RL on half (two seeds) minus the better supervised continuation on the same half
# ---------- 7. multi-fact questions
Q = [x for x in json.load(open(CZ + "match_suite.json")) if x["set"] == "match_test"]; put("matchN", len(Q), 0); put("matchChance", 100 * np.mean([1 / x["meta"]["m"] for x in Q])); put("matchConditions", len({p for x in Q for p in x["meta"]["cand"]}), 0)
for a, nm in (("div_F_WXE", "DirectFacts"), ("sft_s0", "DirectCmp"), ("base", "DirectBase"), ("sft_alld", "DirectAlld"), ("sft14", "DirectFourteen")):
    d = json.load(open(DS + f"out/match_{a}.json")); P = dict(zip(d["ids"], d["pred"])); put(f"match{nm}", 100 * np.mean([P[x["id"]] == x["gold"] for x in Q]))
d = json.load(open(DS + "out/eff_div_F_WXE.json")); ES = dict(zip(d["ids"], d["s0"])); EP = dict(zip(d["ids"], d["pred"]))
def lp(p, k): s = np.array(ES[f"ukb|test|eff|E|{p}|{k[0]}|{k[1]}"][:3]); return float(s[k[2]] - np.log(np.exp(s - s.max()).sum()) - s.max())
put("matchCeiling", 100 * np.mean([int(np.argmax([sum(lp(p, k) for k in x["meta"]["clues"]) for p in x["meta"]["cand"]])) == x["gold"] for x in Q])); put("matchFactAcc", 100 * np.mean([EP[f"ukb|test|eff|E|{p}|{k[0]}|{k[1]}"] == t for x in Q for p, tr in zip(x["meta"]["cand"], x["meta"]["truth"]) for k, t in zip(x["meta"]["clues"], tr)]))
for a, nm in (("ksft", "Check"), ("kctl", "CheckCtl"), ("kctlhi", "CheckCtlHi"), ("krl_b", "CheckRl"), ("krl_proc", "CheckRlProc"), ("ksft_alld", "CheckAlld")):
    d = json.load(open(CZ + f"out/{a}.json")); sc = dict(zip(d["ids"], d["scores"])); r = np.array([sc[x["id"]]["answer"] or 0 for x in Q], float); big = np.array([not (x["meta"]["m"] <= 3 and x["meta"]["c"] <= 2) for x in Q]); put(f"match{nm}", 100 * r.mean()); put(f"match{nm}Large", 100 * r[big].mean()); put(f"match{nm}Small", 100 * r[~big].mean()); yes = []; tru = []
    for x, t in zip(Q, [dict(zip(d["ids"], d["text"]))[x["id"]] for x in Q]):
        ans, tb = KC.parse(t, x["meta"]["m"], x["meta"]["c"])
        if ans is not None: gt = KC.gold_table(x["meta"]); yes += [v for v in tb[ans] if v is not None]; tru += [gt[ans][j] for j, v in enumerate(tb[ans]) if v is not None]
    put(f"match{nm}YesChosen", 100 * np.mean(yes)); put(f"match{nm}YesTruth", 100 * np.mean(tru))
# ---------- 8. cohorts
cf = DS + "../../../CVD_ModelBased/discovery/out/mimic/concordance.json"; cf = "/path/to/workspace/CVD_ModelBased/discovery/out/mimic/concordance.json"
if os.path.exists(cf):
    c = json.load(open(cf)); put("cohortAgree", 100 * c["agree"] / c["directional_both"]); put("cohortTriplesN", c["directional_both"], 0); put("cohortSpearman", c["spearman"], 2)
    # 2026-12-08 review W1: the comparisons on which the cohorts disagree, and how many of them are test questions (UK Biobank C2D two-target; MIMIC-IV any family)
    assert len(c["opposite_examples"]) == c["directional_both"] - c["agree"]; put("cohortDisagreeN", len(c["opposite_examples"]), 0)
    _t2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json")); _mp = __import__("ast").literal_eval(re.search(r"^MAP = (\{.*?\})\s*$", open("/path/to/workspace/CVD_ModelBased/discovery/mimic/m45_concordance.py").read(), re.S | re.M).group(1))
    _uk = {(_t2[x["meta"]["pid"]]["entity"], *sorted((x["meta"]["a"], x["meta"]["b"]))) for x in S_ if x["set"] == "ukb_test_within" and x["meta"]["family"] == "C2D"} if (S_ := json.load(open(DS + "suite.json"))) else set()
    _mm = {(x["meta"]["pid"], *sorted((str(x["meta"].get("a")), str(x["meta"].get("b"))))) for x in S_ if x["set"] == "mimic_test_within"}
    put("cohortDisagreeTestN", sum((o[0], *sorted((o[1], o[2]))) in _uk or (_mp.get(o[0]), *sorted((str(_mp.get(o[1])), str(_mp.get(o[2]))))) in _mm for o in c["opposite_examples"]), 0)
# ---------- 9. additions for the figures: multi-fact accuracy by number of candidates, numbers by family, genetics, reason-then-answer, counts
MW = {2: "Two", 3: "Three", 4: "Four", 6: "Six"}; dD = json.load(open(DS + "out/match_div_F_WXE.json")); PD = dict(zip(dD["ids"], dD["pred"])); dK = json.load(open(CZ + "out/ksft.json")); SK = dict(zip(dK["ids"], dK["scores"])); dH = json.load(open(CZ + "out/kctlhi.json")); SH = dict(zip(dH["ids"], dH["scores"]))
for m_, w in MW.items():
    q = [x for x in Q if x["meta"]["m"] == m_]; put(f"matchM{w}N", len(q), 0); put(f"matchM{w}Chance", 100 / m_); put(f"matchM{w}Direct", 100 * np.mean([PD[x["id"]] == x["gold"] for x in q])); put(f"matchM{w}Check", 100 * np.mean([SK[x["id"]]["answer"] or 0 for x in q])); put(f"matchM{w}CheckSup", 100 * np.mean([SH[x["id"]]["answer"] or 0 for x in q]))
    put(f"matchM{w}Ceiling", 100 * np.mean([int(np.argmax([sum(lp(p, k) for k in x["meta"]["clues"]) for p in x["meta"]["cand"]])) == x["gold"] for x in q]))
for f in ("C2D", "C2B", "B2C", "R2B"):
    m = np.array([r["fam"] == f for r in num]); k = f.replace("2", "to"); put(f"numFam{k}N", m.sum(), 0); put(f"numFam{k}Ref", np.mean([100 * max(0.0, 1 - abs(r["typical"] - r["gold"]) / C.TOL[r["fam"]]) for r in num if r["fam"] == f]))
    for a, nm in (("base", "Base"), ("sft_all2", "SftAll"), ("alld", "Alld")): put(f"numFam{k}{nm}", nscore(G(a))[m].mean())
for a, nm in (("base", "Base"), ("div_K7_all", "Seven"), ("div_K1_C2D", "OneCD")): put(f"fcGenetics{nm}", J["D|" + a]["genetics"]); put(f"fcDrug{nm}", J["D|" + a]["drug"])
RZ = W + "reason/out/"
if os.path.exists(RZ + "sft_r_l400.json"):
    for a, nm in (("base_l400", "ReasonBase"), ("sft_r_l400", "ReasonSft")):
        d = json.load(open(RZ + a + ".json")); P = dict(zip(d["ids"], d["pred"])); RS = dict(zip(d["ids"], d["score"])); _, L0 = load("sft_s0")
        for s, st in (("UkbW", "ukb_test_within"), ("UkbX", "ukb_test_cross"), ("MimW", "mimic_test_within"), ("MimX", "mimic_test_cross")):
            q = [i for i in d["ids"] if i in ID and ID[i]["set"] == st and ID[i]["gold"] != 2]; put(f"fc{nm}{s}", 100 * np.mean([int(np.argmax(RS[i][:2])) == ID[i]["gold"] for i in q]))    # 2026-12-12 (audit T4): forced choice between the two named options, the metric of the letter model beside it (before: the three-option answer, which also counted a 'none' answer as wrong)
            put(f"fc{nm}Three{s}", 100 * np.mean([P[i] == ID[i]["gold"] for i in q]))             # the stated three-option answer after the passage, on directional truths
            if a == "sft_r_l400": put(f"fcReasonLetterSame{s}", 100 * np.mean([int(np.argmax(L0[i][:2])) == ID[i]["gold"] for i in q])); put(f"fcReasonN{s}", len(q), 0)
    if os.path.exists(DS + "out/reason_controls.json"):      # audit T5 (downstream/x95_reason_controls.py): letter answers only on the SAME 2,263 questions and steps; all arms scored over both option orders
        RC = json.load(open(DS + "out/reason_controls.json")); put("countReasonCtlRunsN", sum(k.startswith("ans2263") for k in RC["training"]), 0)
        assert all(RC["training"][k]["dataset_rows"] == RC["training"]["reason"]["dataset_rows"] and RC["training"][k]["global_step"] == json.load(open(W + "reason/sft_r/status.json"))["global_step"] for k in RC["training"] if k.startswith("ans2263")), "text: the control saw the same number of questions and steps"
        for s, st in (("UkbW", "ukb_test_within"), ("UkbX", "ukb_test_cross"), ("MimW", "mimic_test_within"), ("MimX", "mimic_test_cross")):
            o = RC["sets"][st]["fc2"]; assert abs(o["score"]["reason"] - N[f"fcReasonSft{s}"]) < 0.06 and RC["sets"][st]["n"] == N[f"fcReasonN{s}"], st
            put(f"fcReasonCtl{s}", o["score"]["ansonly"]); put(f"fcReasonMainBoth{s}", o["score"]["main"]); ci(f"fcReasonVsCtl{s}", o["diff"]["reason-ansonly"]); ci(f"fcAnsOnlyVsCtlMain{s}", o["diff"]["ansonly-main"])
        assert N["fcReasonVsCtlUkbWHi"] < 0 and N["fcReasonVsCtlUkbXHi"] < 0, "text: written reasoning is below the same-question control on both UK Biobank forms"
        assert N["fcAnsOnlyVsCtlMainUkbWLo"] < 0 < N["fcAnsOnlyVsCtlMainUkbWHi"] and N["fcAnsOnlyVsCtlMainUkbXLo"] < 0 < N["fcAnsOnlyVsCtlMainUkbXHi"], "text: no difference detected between the control and the main model"
        assert N["fcReasonVsCtlMimW"] < 0 and N["fcReasonVsCtlMimX"] < 0 and N["fcReasonVsCtlMimWHi"] > 0 and N["fcReasonVsCtlMimXHi"] > 0, "text: MIMIC-IV points the same way with intervals that include zero"
    _rs = json.load(open(W + "reason/sft_r/status.json")); put("countReasonTrainN", _rs["configuration"]["dataset_rows"], 0); put("countReasonStepsN", _rs["global_step"], 0); put("countReasonNoneN", sum(x["gold"] == 2 for x in json.load(open(W + "reason/traces_sft.json"))), 0)      # audit T5: what the reasoning run was trained on
MF = json.load(open(DS + "train/manifest.json")); ent = json.load(open("/path/to/workspace/CVD_ModelBased/allofus/rwe_rsi/rl/entities.json")) if os.path.exists("/path/to/workspace/CVD_ModelBased/allofus/rwe_rsi/rl/entities.json") else None
for k, f in (("UkbW", "ukb_test_within"), ("UkbX", "ukb_test_cross"), ("MimW", "mimic_test_within"), ("MimX", "mimic_test_cross")): put(f"count{k}N", sum(x["set"] == f for x in S), 0); put(f"count{k}DirN", sum(x["set"] == f and x["gold"] != 2 for x in S), 0)
put("countTrainAlldN", MF["sft_alld"]["n"], 0)
for k, v in MF["sft_alld"]["by"].items(): put("countTrainAlld" + "".join(w.capitalize() for w in k.split()) + "N", v, 0)
put("countCellsN", len(json.load(open(GZ + "cells.json"))), 0); put("countNumTrainN", len(json.load(open(GZ + "mix_sft.json"))), 0); put("countNumAllN", len(json.load(open(GZ + "mix_all2.json"))), 0); put("countMatchTrainN", len(json.load(open(CZ + "k_sft.json"))), 0); put("countCmpTrainN", MF["sft_alld"]["by"]["comparison"], 0); put("countVarietyN", MF["K7_all"]["n"], 0)
for k, a in (("OneCDbig", "K1_C2D_big"), ("OneBCbig", "K1_B2C_big"), ("Nsmall", "N450"), ("Nmid", "N900"), ("Nlarge", "N3600"), ("Ebudget", "E15")): put(f"countDiv{k}N", MF[a]["n"], 0)
def _epochs(run):                                                    # epochs seen at the last logged step (trainer log)
    h = [x for x in json.load(open(DS + f"runs/{run}/log_history.json")) if "step" in x and "epoch" in x]; return h[-1]["epoch"]
for k, a in (("Nsmall", "N450"), ("Seven", "K7_all"), ("Nlarge", "N3600")): put(f"epochDiv{k}", _epochs(a), 1)
for k, a_, b_ in (("effGainAlld", "effAlld", "effBase"), ("effGainMixed", "effMixed", "effBase"), ("effGainMixedOverRef", "effMixed", "effRefTarget"), ("effGainCmpOnlyOverRef", "effCmpOnly", "effRefTarget"), ("numGainAlld", "numAlld", "numBase"), ("numGainAlldOverRef", "numAlld", "numRef"), ("listGainAlld", "listAlld", "listBase"), ("drvGainAlldW", "drvAlldW", "drvBase" + "W"), ("drvGainAlldX", "drvAlldX", "drvBaseX"), ("matchGainDirectAlld", "matchDirectAlld", "matchDirectBase"), ("matchGainCheck", "matchCheck", "matchDirectFacts"), ("fcGainGeneticsSeven", "fcGeneticsSeven", "fcGeneticsBase")): put(k, N[a_] - N[b_])
put("matchGap", N["matchCeiling"] - N["matchDirectFacts"]); put("countNumRlN", len(json.load(open(GZ + "num_all2.json"))), 0); put("countNumImpreciseN", len(json.load(open(GZ + "num_rl2.json"))) - len(json.load(open(GZ + "num_rl.json"))), 0); put("countNumPreciseN", 2 * len(json.load(open(GZ + "num_rl.json"))), 0); put("countListTrainN", len(json.load(open(GZ + "list_sft.json"))), 0)
_old = "/path/to/workspace/CVD_ModelBased/paper/acl2027_rwe_rsi/generated/posttraining_numbers.tex"
if os.path.exists(_old):
    for k, m_ in (("countMimEntTrainN", "ptMimicTrainEntities"), ("countMimEntValN", "ptMimicValEntities"), ("countMimEntTestN", "ptMimicTestEntities")):
        g_ = re.search(r"\\newcommand\{\\" + m_ + r"\}\{([\d,]+)\}", open(_old).read())
        if g_: put(k, int(g_.group(1).replace(",", "")), 0)
put("effCmpOnlyBelowRef", N["effRefTarget"] - N["effCmpOnly"]); _sh = {}
for x in U: _sh.setdefault((x["set"], x["meta"]["family"]), []).append(x["gold"] == 2)
put("noneShareMax", 100 * max(np.mean(v) for v in _sh.values()), 0); put("noneShareBtoCW", 100 * np.mean(_sh[("ukb_test_within", "B2C")]), 0); put("noneShareCtoDW", 100 * np.mean(_sh[("ukb_test_within", "C2D")]), 0)
# 2026-12-08 review W6: UK Biobank test entities in All of Us training questions (downstream/x81_aou_overlap.py -> out/aou_overlap.json); 'group' = the AoU question is about the entity
AO = json.load(open(DS + "out/aou_overlap.json")); put("aovEntN", AO["n_test_entities"], 0); put("aovNamedN", AO["n_exposed"], 0); put("aovGroupN", AO["n_exposed_group"], 0)
for kd, nm in (("gene", "Gene"), ("drug", "Drug"), ("cond", "Cond")): put(f"aovKind{nm}N", AO["by_kind_group"][kd][0], 0); put(f"aovGroup{nm}N", AO["by_kind_group"][kd][1], 0); put(f"aovNamed{nm}N", AO["by_kind"][kd][1], 0)
for k_, s_ in (("UkbW", "UkbW"), ("UkbX", "UkbX")):
    for lab, l_ in (("exposed", "Exp"), ("not", "Not")):
        put(f"aov{s_}{l_}N", AO[f"group|{k_}|{lab}|n"], 0)
        for m_, nm in (("base", "Base"), ("mimicaou", "Mimicaou"), ("joint", "Joint"), ("ukbmimic", "Ukbmimic")): put(f"aov{s_}{l_}{nm}", AO[f"group|{k_}|{lab}|{m_}"])
    for m_, nm in (("mimicaou", "Mimicaou"), ("joint", "Joint"), ("ukbmimic", "Ukbmimic")): ci(f"aovGain{s_}{nm}", AO[f"group|{k_}|gapdiff|{m_}"])
assert all(N[f"aovGain{s_}{nm}Lo"] < 0 < N[f"aovGain{s_}{nm}Hi"] for s_ in ("UkbW", "UkbX") for nm in ("Mimicaou", "Joint")), "text: gain on AoU-exposed and unexposed UKB test questions does not differ (intervals include zero)"
_xc = DS + "out/cross_cohort_overlap.json"          # written by downstream/x80_cross_cohort_overlap.py
if os.path.exists(_xc):
    xc = json.load(open(_xc)); put("xcoUkbTestCondN", xc["ukb_test_conditions"]["n"], 0); put("xcoUkbExposedN", len(xc["ukb_test_conditions"]["matched_to_mimic_train"]), 0); put("xcoMimTestN", xc["mimic_test_diseases"]["n"], 0); put("xcoMimExposedN", len(xc["mimic_test_diseases"]["matched_to_ukb_train"]), 0)
    for st_, k_ in (("ukb_test_within", "UkbW"), ("ukb_test_cross", "UkbX"), ("mimic_test_within", "MimW"), ("mimic_test_cross", "MimX")):
        for lab_, l_ in (("exposed", "Exp"), ("not", "Not")): r_ = xc[st_ + "|" + lab_]; put(f"xco{k_}{l_}N", r_["n"], 0); put(f"xco{k_}{l_}Base", r_["untrained"]); put(f"xco{k_}{l_}Own", r_["own"]); put(f"xco{k_}{l_}Joint", r_["joint"])
T2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json")); put("countEntN", len(T2), 0)
for sp, k in (("train", "Train"), ("val", "Val"), ("test", "Test")): put(f"countEnt{k}N", sum(v["split"] == sp for v in T2.values()), 0)
for kd in sorted({v["kind"] for v in T2.values()}): put("countEntKind" + kd.capitalize() + "N", sum(v["kind"] == kd for v in T2.values()), 0)
put("countRegionDN", 169508, 0); put("countRegionHoneN", 138257, 0); put("countRegionHtwoN", 194402, 0); put("countUkbN", 169508 + 138257 + 194402, 0)       # the region sizes fixed in discovery/dv_spec.py (KAPPA)
_EX = json.load(open(W + "aou_v5x/out_v2/paper_example.json")); put("aouExamplePoolN", _EX["pool"], 0); put("aouExampleFamN", _EX["n"], 0)       # Figure 2 example: chosen for clinical interest (2026-12-10, a31_paper_example.py) from the early-sign pick test questions the untrained model misses and the joint model answers
# regions are disjoint groups of assessment centres (downstream/x82_region_centres.py -> out/region_centres.json, counts only)
RC = json.load(open(DS + "out/region_centres.json"))
assert RC["people_per_region"] == {"D": 169508, "H1": 138257, "H2": 194402} and RC["centres_split_across_regions"] == 0
put("countCentresN", RC["n_centres"], 0); put("countCentresDN", RC["centres_per_region"]["D"], 0); put("countCentresHoneN", RC["centres_per_region"]["H1"], 0); put("countCentresHtwoN", RC["centres_per_region"]["H2"], 0)
# 2026-12-07 rule-defined typing of every comparison question (downstream/t40_typing.py -> out/typing.json): cell x operator x knowledge requirement
TY = json.load(open(DS + "out/typing.json")); put("typCellsN", TY["totals"]["cells"], 0); put("typTypesN", TY["totals"]["types"], 0)
for co, c_ in (("ukb", "Ukb"), ("mimic", "Mim")):
    for op, o_ in (("row", "Row"), ("column", "Col")):
        for k, k_ in (("target", "Target"), ("pair", "Pair"), ("tie", "Tie"), ("entity", "Entity"), ("none-answer", "None")): put(f"typ{c_}{o_}{k_}N", TY["knowledge_core"].get(f"{co}|{op}|{k}", 0), 0)
        put(f"typ{c_}{o_}TrainN", sum(n for kk, n in TY["counts"].items() if kk.startswith(co + "|") and kk.endswith(f"|{op}|train")), 0)
        put(f"typ{c_}{o_}TestN", sum(n for kk, n in TY["counts"].items() if kk.startswith(co + "|") and kk.endswith(f"|{op}|test")), 0)
assert TY["checks"]["every_question_typed"] and TY["checks"]["cells_distinct"]
_TT = [r"\begin{table*}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}llllrrrrrr@{}}", r"\toprule",
       r" & & & & \multicolumn{2}{c}{Train} & \multicolumn{4}{c}{Test} \\ \cmidrule(lr){5-6}\cmidrule(l){7-10}",
       r"Cohort & Exposure & Outcome & Measure & row & col. & row & col. & target & pair \\", r"\midrule"]
for _k, _c in TY["cells"].items():
    co, f = _k.split("|"); g = lambda op, sp: TY["counts"].get(f"{co}|{f}|{op}|{sp}", 0); h = lambda kk: TY["knowledge"].get(f"{co}|{f}|row|{kk}", 0)
    _TT.append(" & ".join([{"ukb": "UKB", "mimic": "MIMIC"}[co], _c["exposure"], _c["outcome"].replace(" (level or yearly trend)", " (level, trend)"), _c["measure"].replace("standardised", "std.").replace("difference vs matched non-starters", "diff. vs matched non-starters")] + [f"{g(op, sp):,}" for sp in ("train", "test") for op in ("row", "column")] + [f"{h('target'):,}", f"{h('pair'):,}"]) + r" \\")
_TT += [r"\bottomrule", r"\end{tabular}", r"\caption{Rule-defined question types of the comparison bank. Each row is a cell type, defined by exposure kind, outcome kind and effect measure as read from the specification of the effect table. The columns row and col.\ give the operator, which is two targets for one entity or two entities for one target. The column target counts test row questions with a directional answer that the target rule built from training entities answers correctly, and the column pair counts those it does not. Only pair questions require knowledge of the specific pair of entity and target, and the rule ties on " + f"{TY['knowledge_core'].get('ukb|row|tie', 0)}" + r" further UK Biobank test questions. Counts cover all test questions, while the MIMIC-IV results use a scored subset.}", r"\label{tab:typing}", r"\end{table*}"]
open(OUT + "typing.tex", "w").write("\n".join(_TT) + "\n")
CP = json.load(open(DS + "out/compute.json"))          # 2026-12-07 downstream/x90_compute.py: logged wall-clock training time of the reported runs
_CT = [r"\begin{table*}[t]", r"\centering\footnotesize", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lrrrl@{}}", r"\toprule", r"Run & Rows & Steps & Min. & GPU \\", r"\midrule"]
_CL = {"Matched pair: true (GX)": "Questions in groups: true answers", "Matched pair: permuted (WGX)": "Questions in groups: permuted answers", 
       "Variety: 450 q, 7 families": "Variety: 7 families", "Variety: 900 q, 7 families": "Variety: 7 families", "Variety: 1,800 q, 7 families": "Variety: 7 families", "Variety: 3,600 q, 7 families": "Variety: 7 families"}
for _k, _r in CP.items():
    _CT.append(f"{_CL.get(_k, _k).replace(': ', ', ').replace('Main SFT', 'Main post-training').replace('all-designs SFT', 'the all-designs model')} & {_r['rows']:,} & {_r['steps']} & " + (f"{_r['seconds'] / 60:.0f}" if _r["seconds"] else "n/a") + " & " + ({"NVIDIA A100-SXM4-80GB": "A100", "NVIDIA H100 NVL": "H100"}.get(_r["gpu"], "n/a")) + r" \\")
_CT += [r"\bottomrule", r"\end{tabular}", r"\caption{Training compute, given as logged wall-clock minutes of one run on one GPU with LoRA adapters. Cards were shared with other jobs, so times are upper bounds. The RL rows use GRPO with 32 questions $\times$ 8 sampled answers per step, and the matched supervised controls see 32 questions per step.}", r"\label{tab:compute}", r"\end{table*}"]
open(OUT + "compute.tex", "w").write("\n".join(_CT) + "\n")
put("cmpMainMin", CP["Main SFT, Qwen2.5-7B (seed 0)"]["seconds"] / 60, 0); put("cmpVarietyMin", CP["Variety: 1,800 q, 7 families"]["seconds"] / 60, 0); put("cmpRlMin", CP["RL on numbers, from all-designs SFT (50 steps)"]["seconds"] / 60, 0); put("cmpSupMin", CP["Matched supervised control, from all-designs SFT (50 steps)"]["seconds"] / 60, 1); put("cmpRlTokM", CP["RL on numbers, from all-designs SFT (50 steps)"]["tokens"] / 1e6); put("cmpSupTokM", CP["Matched supervised control, from all-designs SFT (50 steps)"]["tokens"] / 1e6)
put("typUkbRowPairPct", 100 * N["typUkbRowPairN"] / (N["typUkbRowPairN"] + N["typUkbRowTargetN"] + N["typUkbRowTieN"]))
put("typMimRowPairPct", 100 * N["typMimRowPairN"] / (N["typMimRowPairN"] + N["typMimRowTargetN"] + N["typMimRowTieN"]))
# 2026-12-07 label controls on the main bank (t20/t21/t22 -> train/sft_*.json; d25_within_pair.py --json): the pair-balanced score of models trained on the same
# questions with other targets. INV inverted directions, SHF letters permuted within cohort x family x form, RND uniform letters, WGS answers permuted inside groups
# that share everything but the entity (or target) that varies; GX / WGX the matched pair on the questions in groups of two or more (true / permuted answers, mean of runs).
for a_, nm in (("sft_INV", "Inv"), ("sft_SHF", "Shf"), ("sft_RND", "Rnd"), ("sft_WGS", "Wgs"), ("sft_GX*", "Gx"), ("sft_WGX*", "Wgx")):
    for s_, k_ in _WS:
        if f"{k_}|{a_}" in WP["bal"]: put(f"lc{nm}{s_}", WP["bal"][f"{k_}|{a_}"][0])
    if a_ in WP.get("nruns", {}): put(f"lc{nm}RunsN", WP["nruns"][a_], 0)
for (a_, b_), nm in ((("sft_GX*", "sft_WGX*"), "GxWgx"), (("sft*", "sft_WGS"), "SftWgs"), (("sft_SHF", "base"), "ShfBase"), (("sft_RND", "base"), "RndBase"), (("sft_INV", "base"), "InvBase")):
    for s_, k_ in _WS:
        if f"{k_}|{a_}-{b_}" in WP["diff"]: ci(f"lcDiff{nm}{s_}", WP["diff"][f"{k_}|{a_}-{b_}"])
if "lcShfUkbW" in N:
    assert all(N[f"lc{nm}{s_}"] < N[f"cellBaseSeven{s_}"] for nm in ("Shf", "Rnd", "Inv") for s_, _ in _WS), "text: shuffled / random / inverted targets end below the untrained model"
    assert all(N[f"lcInv{s_}"] < 50 for s_, _ in _WS), "text: inverted targets end below 50 (the inversion carries over to unseen entities)"
    # 2026-12-08 review W1: what entity-free training gives (permuted in groups minus untrained) and what the true answers add on top (true minus permuted, every interval above zero)
    put("lcGainWgxBaseMin", min(N[f"lcWgx{s_}"] - N[f"cellBaseSeven{s_}"] for s_, _ in _WS)); put("lcGainWgxBaseMax", max(N[f"lcWgx{s_}"] - N[f"cellBaseSeven{s_}"] for s_, _ in _WS))
    assert all(N[f"lcDiffGxWgx{s_}Lo"] > 0 for s_, _ in _WS), "text: true minus permuted answers, every interval above zero"
    put("lcGainGxWgxMin", min(N[f"lcDiffGxWgx{s_}"] for s_, _ in _WS)); put("lcGainGxWgxMax", max(N[f"lcDiffGxWgx{s_}"] for s_, _ in _WS))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import pt2_aou; pt2_aou.add(N); pt2_aou.tables(OUT)
_JV = [k for k in N if k.startswith("cohGainJointVsUkbmimic") and not k.endswith(("Lo", "Hi"))]; assert all(N[k + "Lo"] < 0 < N[k + "Hi"] for k in _JV), "text: every joint-minus-UKB+MIMIC interval includes zero"
put("cohGainJointRangeMin", min(N[k] for k in _JV)); put("cohGainJointRangeMax", max(N[k] for k in _JV))        # 2026-12-04: All of Us, the third cohort (pt2_aou.py, with its own assertions)
json.dump(N, open(OUT + "pt2.json", "w"), indent=1)
# 2026-12-08 frontier closed-book baseline on samples of the UKB test (downstream/d43_frontier_paper_baseline.py -> out/frontier_paper.json: forced choice,
# d46_frontier_paper_3opt.py -> out/frontier_paper3.json: the unchanged three-option question). Both orders of A/B; Qwen runs scored on the same questions.
_fp, _fp3 = DS + "out/frontier_paper.json", DS + "out/frontier_paper3.json"
if os.path.exists(_fp):
    A_ = json.load(open(_fp))["arms"]
    # 2026-12-08: API models are scored in the asked option order, as the Qwen runs are (one order); the swapped order moves Sonnet's forced choice by at most frSonnetOrderMax
    for arm, nm in (("claude-sonnet-5-5 asked", "Sonnet"), ("claude-haiku-5-5 asked", "Haiku"), ("target rule", "Rule")):
        for k, kn in (("uw_all", "W"), ("ux", "X"), ("pairs_uw", "PairW"), ("pairs_ux", "PairX")):
            if isinstance(A_.get(arm, {}).get(k), (int, float)): put(f"fr{nm}{kn}", A_[arm][k])
    put("frSonnetOrderMax", max(abs(A_["claude-sonnet-5-5 asked"][k] - A_["claude-sonnet-5-5 both orders"][k]) for k in ("uw_all", "ux", "pairs_uw", "pairs_ux")))
    for k, kn in (("uw_all", "W"), ("ux", "X"), ("pairs_uw", "PairW"), ("pairs_ux", "PairX")):
        v = [A_[r][k] for r in ("sft_s0", "sft_s1") if r in A_ and isinstance(A_[r].get(k), (int, float))]
        if v: put(f"frSft{kn}", np.mean(v))
    # 2026-12-08 review: paired forced-choice differences with entity-cluster intervals on the same sample (downstream/x87_frontier_fc_diffs.py -> out/frontier_fc_diffs.json)
    FD = json.load(open(DS + "out/frontier_fc_diffs.json"))
    for f_ in ("W", "X"):
        assert abs(FD[f_]["point"]["sonnet"] - N[f"frSonnet{f_}"]) < 0.05 and abs(FD[f_]["point"]["sft"] - N[f"frSft{f_}"]) < 0.05, "x87 reproduces d43"
        for k, kn in (("sonnet-sft", "SonnetSft"), ("haiku-sft", "HaikuSft"), ("sonnet-haiku", "SonnetHaiku")): ci(f"frDiff{kn}{f_}", FD[f_]["diff"][k][:3])
    put("frFcClustersWN", FD["W"]["clusters"], 0); put("frFcClustersXN", FD["X"]["clusters"], 0)
    for f_ in ("W", "X"):          # like-for-like: the trained 7B asked the API models' two-option prompt (x88 suite_forced.json, runs fc2_sft_s0/s1)
        put(f"frSftForced{f_}", FD[f_]["point"]["sftforced"]); ci(f"frDiffSonnetSftForced{f_}", FD[f_]["diff"]["sonnet-sftforced"][:3]); ci(f"frDiffSftForcedSft{f_}", FD[f_]["diff"]["sftforced-sft"][:3])
    assert all(N[f"frDiffSftForcedSft{f_}Lo"] < 0 < N[f"frDiffSftForcedSft{f_}Hi"] or N[f"frDiffSftForcedSft{f_}"] == 0 for f_ in ("W", "X")), "text: the prompt format does not move the 7B"
    assert N["frDiffSonnetSftWLo"] < 0 < N["frDiffSonnetSftWHi"] and N["frDiffSonnetSftXLo"] > 0, "text: Sonnet above the trained 7B on two-entity, not detectably on two-target"
    put("frSftRunsN", len([r for r in ("sft_s0", "sft_s1") if r in A_]), 0)
if os.path.exists(_fp3):
    A3 = json.load(open(_fp3))["arms"]
    for arm, nm in (("claude-sonnet-5-5 asked", "Sonnet"), ("claude-haiku-5-5 asked", "Haiku"), ("always 'no clear difference'", "None")):
        for k, kn in (("all", "All"), ("none", "None"), ("dir", "Dir")):
            if isinstance(A3.get(arm, {}).get(k), (int, float)): put(f"frThree{nm}{kn}", A3[arm][k])
    for k, kn in (("all", "All"), ("none", "None"), ("dir", "Dir")):
        v = [A3[r][k] for r in ("sft_s0", "sft_s1") if r in A3]
        if v: put(f"frThreeSft{kn}", np.mean(v))
    put("frThreeSonnetBothAll", A3["claude-sonnet-5-5 both orders"]["all"])
# 2026-12-08 review W2: the API models told the answer rule (margin, |z|, both regions), alone and with eight solved UK Biobank training questions of the same family
# and form (downstream/d47_frontier_told_rule.py -> out/frontier_paper3_rule.json); paired cluster-bootstrap differences (x83_frontier_rule_diffs.py -> out/frontier_rule_diffs.json)
# 2026-12-08 in-context baseline: the untrained open model given the same rule (+ 8 solved training questions) on the whole UKB comparison test
# (downstream/x84_icl_suite.py -> d10_eval.py --suite -> x85_icl_report.py -> out/icl_report.json); sft = mean of seeds 0 and 1
_ic = DS + "out/icl_report.json"
if os.path.exists(_ic):
    IC = json.load(open(_ic))
    for arm, nm in (("base", "Base"), ("icl_base_rule", "Rule"), ("icl_base_ruleex", "Ruleex"), ("sft", "Sft"), ("base14", "BaseFourteen"), ("icl_base14_ruleex", "RuleexFourteen"), ("icl_base_retr", "Retr")):
        for f, fn in (("one", "One"), ("two", "Two")):
            if f"{arm}|{f}" in IC["arms"]:
                for m_, mn in (("fc", "Fc"), ("bal", "Bal"), ("three", "Three"), ("none", "None")): put(f"icl{mn}{nm}{fn}", IC["arms"][f"{arm}|{f}"][m_])
    assert abs(N["iclFcSftOne"] - N["fcSftSevenUkbW"]) < 0.06 and abs(N["iclBalSftTwo"] - N["cellSftSevenUkbX"]) < 0.06, "icl report reproduces Tables 1-2"
    for key, nm in (("icl_base_ruleex-base", "RuleexVsBase"), ("sft-icl_base_ruleex", "SftVsRuleex"), ("icl_base14_ruleex-base14", "RuleexFourteenVsBase"), ("sft-icl_base14_ruleex", "SftVsRuleexFourteen"), ("icl_base_retr-base", "RetrVsBase"), ("sft-icl_base_retr", "SftVsRetr")):
        for f, fn in (("one", "One"), ("two", "Two")):
            if f"{key}|{f}" in IC["diff"]:
                for m_, mn in (("fc", "Fc"), ("bal", "Bal"), ("three", "Three")): ci(f"iclGain{mn}{nm}{fn}", IC["diff"][f"{key}|{f}"][m_])
# 2026-12-08 review 3 (downstream/x86_review3_analyses.py -> out/review3_analyses.json): A target rule on the derived two-target comparisons;
# B prior-contradicting subset (both other untrained backbones wrong); C nearest-entity lookup without a language model; D RL against supervised + target-rule tie-break
LC2 = json.load(open(DS + "train/label_controls2.json")); put("lcTrainN", LC2["questions"], 0); put("lcGroupedN", LC2["wgx_questions"], 0); put("lcGroupsN", LC2["wgx_groups"], 0)
put("lcUngroupedPct", 100 * (1 - LC2["wgx_questions"] / LC2["questions"])); put("lcWgsSamePct", LC2["wgs_target_equals_true"]); put("lcWgxSamePct", LC2["wgx_target_equals_true"]); put("lcShfSamePct", LC2["shf_target_equals_true"])
RA = json.load(open(DS + "out/review3_analyses.json"))
put("drvRuleW", RA["A"]["target_rule"]); ci("drvGainAlldVsRuleW", RA["A"]["alld_minus_rule"]); assert abs(RA["A"]["alld"] - N["drvAlldW"]) < 0.06
for f, fn in (("one", "One"), ("two", "Two")):
    B_ = RA["B"][f]; put(f"pc{fn}N", B_["n_sub"], 0); put(f"pcAll{fn}N", B_["n_all"], 0); put(f"pcRule{fn}", B_["rule_on_sub"])
    for a_, nm in (("base", "Base"), ("sft", "Sft"), ("gx", "Gx"), ("wgx", "Wgx")): put(f"pc{nm}{fn}", B_[a_][0])
    for a_, nm in (("sft-base", "SftBase"), ("gx-wgx", "GxWgx"), ("sft-wgx", "SftWgx")): ci(f"pcGain{nm}{fn}", B_[a_])
    for k_, kn in ((1, "Kone"), (5, "Kfive")): put(f"nnFc{fn}{kn}", RA["C"][f"k{k_}|{f}"]["fc"][0]); put(f"nnBal{fn}{kn}", RA["C"][f"k{k_}|{f}"]["bal"])
assert N["pcGainGxWgxOneLo"] < 0 < N["pcGainGxWgxOneHi"] and N["pcGainGxWgxTwoLo"] < 0 < N["pcGainGxWgxTwoHi"], "text: on prior-contradicting questions true answers do not beat permuted ones"
put("rlTieSupRule", RA["D"]["sup_rule_tiebreak"][0]); ci("rlTieRlMinusSupRuleDiff", RA["D"]["rl_minus_sup_tiebreak"], 2); put("rlTieRuleRightOnTies", RA["D"]["rule_right_on_sup_ties"])
assert abs(RA["D"]["rl_minus_sup"][0] - N["rlTopTestWDiff"]) < 0.01 and RA["D"]["rl_minus_sup_tiebreak"][1] < 0 < RA["D"]["rl_minus_sup_tiebreak"][2]
_fr = DS + "out/frontier_rule_diffs.json"
if os.path.exists(_fr):
    FR = json.load(open(_fr)); assert abs(FR["point"]["sft_mean"][0] - N["frThreeSftAll"]) < 0.06 and abs(FR["point"]["sonnet_asked"][0] - N["frThreeSonnetAll"]) < 0.06
    for arm, nm in (("sonnet_rule", "SonnetRule"), ("sonnet_rule_ex", "SonnetRuleEx"), ("haiku_rule", "HaikuRule")):
        for j, kn in enumerate(("All", "None", "Dir")): put(f"frThree{nm}{kn}", FR["point"][arm][j])
    for key, nm in (("sonnet_rule-sonnet_asked", "RuleVsAsked"), ("sonnet_rule_ex-sonnet_asked", "RuleExVsAsked"), ("sonnet_rule_ex-sft_mean", "RuleExVsSft"), ("sonnet_rule_ex-sonnet_rule", "RuleExVsRule")):
        for j, kn in enumerate(("All", "None", "Dir")): ci(f"frGain{nm}{kn}", FR["diff"][key][j])
    put("frRuleClustersN", FR["clusters"], 0)
def fmt(k): return f"{N[k]:.0f}" if k.startswith("lokoPct") else (f"{N[k]:+.1f}" if k.startswith(("lcDiff", "frDiff")) else _fmt(k))
def _fmt(k): return (f"{int(N[k]):,}" if k.endswith("N") or "Runs" in k or k.endswith("Conditions") or k in ("drvNW", "drvNX") else (f"{N[k]:+.2f}" if "Diff" in k or "SupGain" in k or "VsAll" in k else (f"{N[k]:+.1f}" if "Gain" in k or "VsCtl" in k else (f"{N[k]:.2f}" if "Corr" in k or "Auc" in k or k == "cohortSpearman" else (f"{N[k]:.0f}" if k.startswith("noneShare") else f"{N[k]:.1f}")))))
def macro(k): return "\\newcommand{\\n" + k + "}{" + fmt(k) + "}"
json.dump({k: fmt(k) for k in N}, open(OUT + "pt2_fmt.json", "w"), indent=1)
open(OUT + "numbers.tex", "w").write("% generated by scripts/pt2_numbers.py - do not edit\n" + "\n".join(macro(k) for k in sorted(N)) + "\n"); print(len(N), "numbers ->", OUT + "pt2.json")
import pt2_style; pt2_style.write_deltas(OUT, N)   # generated/deltas.tex: \n<key>Sg / \n<key>Mk, the coloured variants of every difference that has an interval (table styling, 2026-12-08)
for k in ("fcBaseSevenUkbW", "fcSftSevenUkbW", "fcSftQthreeUkbW", "divOneFamilyMean", "divSevenall", "effCmpOnly", "effMixed", "numSftHalf", "drvSftHalfW", "rlTopTestWDiff", "rlTopValXDiff", "rlAlldTestWDiff", "matchDirectFacts", "matchCheck", "matchCeiling", "matchCheckYesChosen"): print(f"  {k} = {N.get(k)}", N.get(k + "Lo", ""), N.get(k + "Hi", ""))
