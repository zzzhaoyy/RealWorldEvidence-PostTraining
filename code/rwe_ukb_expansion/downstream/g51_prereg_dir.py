#!/usr/bin/env python3
"""Pre-registration of the direction-steered acquisition experiment (2026-12-14). Written BEFORE any run of it exists: the script refuses to write when a
file out/gd_* or train/gd_* exists. Usage: python g51_prereg_dir.py -> out/g_dir_prereg.json (written once; a second call only verifies the hashes)"""
import json, os, sys, glob, hashlib, datetime
H = os.path.dirname(os.path.abspath(__file__)) + "/"; F = H + "out/g_dir_prereg.json"
sha = lambda p: hashlib.sha256(open(H + p, "rb").read()).hexdigest()
FILES = ["g50_dir_run.py", "g52_dir_report.py", "g40_exposure.py", "out/g_exposure.json", "d10_eval.py", "evalguard.py", "suite_gpool.json", "suite_gconf.json", "out/g_types.json", "out/g_conf_types.json"]
P = dict(
    written=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
    motivation="Request 2026-12-13: test which training data give a gain on which answers and use that structure to design a training whose direction can be chosen. Two pre-registered grids (out/g_conf_report.json, out/g_small_report.json) had found no selection rule better than the same number of answers for every question type.",
    transfer_map="g40_exposure.py on the DEVELOPMENT runs only (25 runs x 4 rounds, test entities, suite_gtest.json): the same test question was answered by 100 models whose training sets held or did not hold answers sharing its transfer unit; question and (run, round, type) fixed effects. Points per answer-sharing unit seen at least once: sgn same target +16.2 [13.4, 19.1]; con same modifier +15.1 [9.6, 20.9], same target +2.4; row same target pair +4.3 [3.3, 5.3], a shared target +4.3 [1.1, 7.0], the same pair asked in the other polarity -1.6 [-2.4, -0.8]; col same target +0.1 [-0.6, 0.8]; answers of other operators about the same target: no effect in any operator. The log2 coefficients are frozen in MAP of g50_dir_run.py. No validation question and no confirmatory run entered the map.",
    setting="Label-release budget on the precomputed pool (14,439 answers about training entities, 27 rule-defined types): 300 answers, one training of 300 steps from the base model (the recipe of round 1 of g20_loop.py), scored on the confirmatory test (suite_gconf.json, validation entities). Every arm gives every type the same number of answers; arms differ only in which answers are taken inside a type.",
    arms=dict(BAL="uniform draw inside a type", COV="greedy maximisation of the transfer the map predicts, over all units of the type",
              DIR="the same greedy rule for a direction = one half of the target names (blake2b('dir|split|target') mod 2), three independent splits, two halves each",
              PERM="label control of DIR on split 1: the same questions, answers permuted among the selected questions of the same type"),
    grid=dict(runs=["BAL", "COV", "DIR1A", "DIR1B", "DIR2A", "DIR2B", "DIR3A", "DIR3B", "PERM1A", "PERM1B"], seeds=[5, 6, 7], evaluations=30,
              rule="Every run x seed is run with g50_dir_run.py. No arm, split, seed or setting is added, dropped or changed after this file is written. A crashed or stopped run is repeated with the same arguments. Nothing is reported until all 30 evaluations exist (g52_dir_report.py refuses before)."),
    primary_metric="Forced choice between the two directions on directional validation questions, per question type; macro = mean over the scored types with at least 10 such questions inside the mask; seeds averaged.",
    primary_comparisons=dict(S="steering: DIR(split, half) minus DIR(split, other half) on the questions whose targets all lie in (split, half); mean over the six (split, half)",
                             G="directed gain: DIR(split, half) minus BAL on the same questions; mean over the six (split, half)",
                             K="general coverage: COV minus BAL on all questions"),
    predictions_of_the_map=dict(S=5.20, G=2.40, K=0.38, by_operator_S="row 8 to 10, sgn 10 to 12, con 3 to 5, col 0", cost="other direction minus BAL on own questions -2.8",
                                note="computed before any run from the selections and the question metadata (scratch script predict_dir.py, same formula as g52_dir_report.py). K is predicted to be too small for this design to detect; it is registered so that a null is not read as a failure of the map."),
    decision_rule="Two-sided bootstrap p-values (2,000 draws; validation clusters resampled, a question weighted by the product of the multiplicities of its distinct clusters; the three seeds resampled within each arm in the same draw), Holm correction over S, G and K at 0.05. A comparison counts as supported only with adjusted p < 0.05 and a positive point estimate.",
    secondary=["cost of steering: DIR(other half) minus BAL on own questions, and DIR minus BAL on all questions", "label control on split 1: DIR minus PERM and PERM minus BAL on the questions of the trained half", "S and G by operator, against the pattern the map predicts", "rank correlation over types of predicted and observed S", "per-type values"],
    known_limits="(1) Third pre-registered use of the validation entities; earlier uses tested other hypotheses and none of their outputs entered this design. (2) Steering is a low bar: answers about a target are expected to help questions about that target. The informative parts are the size against BAL, the cost outside the direction, the operator pattern (zero for col) and the label control. (3) Three seeds per arm; differences of 1 to 2 points on the macro score cannot be detected. (4) Directions are arbitrary halves of the target names, not clinical categories. (5) The map is observational within randomised draws and additive; interference between units is not modelled.",
    hashes={f: None for f in FILES})
if os.path.exists(F):
    old = json.load(open(F)); bad = [f for f, h in old["hashes"].items() if sha(f) != h]; print("pre-registration of", old["written"], "| files changed since:", bad or "none"); sys.exit(1 if bad else 0)
exist = glob.glob(H + "out/gd_*") + glob.glob(H + "train/gd_*") + glob.glob(H + "runs/gd_*")
if exist: print("REFUSED: outputs of the experiment already exist:", exist[:4]); sys.exit(2)
P["hashes"] = {f: sha(f) for f in FILES}; json.dump(P, open(F, "w"), indent=1); os.chmod(F, 0o444); print("written", F, P["written"])
