#!/usr/bin/env python3
"""Pre-registration of the scaling experiment (2026-12-15). Refuses to write when any out/gv_*, train/gv_* or runs/gv_* exists.
Usage: python h11_prereg_scale.py -> out/h_scale_prereg.json (written once; a second call only verifies the hashes)"""
import json, os, sys, glob, hashlib, datetime
H = os.path.dirname(os.path.abspath(__file__)) + "/"; F = H + "out/h_scale_prereg.json"
sha = lambda p: hashlib.sha256(open(p if p.startswith("/") else H + p, "rb").read()).hexdigest()
FILES = ["h10_scale_run.py", "h12_scale_report.py", "d10_eval.py", "evalguard.py", "../cpt_focus_v1/why_cpt/train_ablation.py", "suite_gpool.json", "suite_gconf.json", "suite_gtest.json", "out/g_types.json", "out/g_conf_types.json", "out/gr_BASE_test.json", "out/g_test_base.json"]
P = dict(
    written=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
    motivation="Asked for: a scaling statement: the more cohort answers, the better. The existing budget curve stops at 1,200 answers trained for 300 steps (84.4) and its upper reference is the whole pool trained for 903 steps (90.5), so volume and compute are mixed and nothing is known between 1,200 and 14,439 answers.",
    hypothesis="At the same training compute, accuracy on unseen entities keeps rising with the number of distinct cohort answers up to the whole pool.",
    setting="One supervised training from the base model, 903 steps, batch 32, lr 1e-4 for every run. Nested random subsets with the pool's own mix of question types. Training entities are the same at every size, so volume here means more questions about the same entities, outcomes and effect tables, not new cohorts or new entities.",
    grid=dict(arms=["V450", "V900", "V1800", "V3600", "V7200", "V14439"], seeds=[20, 21, 22, 23, 24], control="P14439 (answers permuted inside a type), seeds 20, 21, 22", runs=33, evaluations=66, rule="No arm, seed or setting is added, dropped or changed after this file is written. A crashed run is repeated with the same arguments. Nothing is reported until all evaluations exist."),
    primary=["P1: V14439 minus V900, macro over the 23 scored types of the confirmatory test", "P2: V14439 minus V3600, same score", "Holm over the two, two-sided bootstrap p < 0.05 and a positive value; clusters and seeds resampled (seeds as blocks), 2,000 draws."],
    secondary=["every doubling", "slope per doubling up to and from 1,800 answers and their difference (diminishing returns)", "by form of question: two entities (entity-blind rule = 50), one entity with two targets, effect modification, single effect", "whole pool minus permuted control", "whole pool minus the entity-blind rule fitted on the whole pool", "the same on the development test"],
    expectation="Written before any run. V900 about 81 to 83, V3600 about 86 to 88, V14439 about 90 to 91. P1 supported; P2 more likely than not. The gain per doubling falls with size. The control stays near the untrained model.",
    known_limits="(1) Seventh use of the validation entities. (2) At fixed steps small subsets are seen for many epochs (64 at 450 answers, 2 at 14,439), so part of a difference can be overfitting of small sets. (3) One model size. (4) It says nothing about volume from new entities, outcomes or cohorts.",
    hashes={})
if os.path.exists(F):
    old = json.load(open(F)); bad = [f for f, h in old["hashes"].items() if sha(f) != h]; print("pre-registration of", old["written"], "| files changed since:", bad or "none"); sys.exit(1 if bad else 0)
ex = glob.glob(H + "out/gv_*") + glob.glob(H + "train/gv_*") + glob.glob(H + "runs/gv_*")
if ex: print("REFUSED: outputs exist", ex[:4]); sys.exit(2)
P["hashes"] = {f: sha(f) for f in FILES}; json.dump(P, open(F, "w"), indent=1); os.chmod(F, 0o444); print("written", F, P["written"])
