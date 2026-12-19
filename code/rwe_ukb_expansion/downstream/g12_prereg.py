#!/usr/bin/env python3
"""Pre-registration of the confirmatory acquisition run (audit R06 / N1 / N4 / N5 / N6, 2026-12-12). Written BEFORE any model is evaluated on suite_gconf.json:
the script refuses to write when a confirmatory output (out/gc_*) already exists. It freezes the code and data by hash and states the analysis.
Usage: python g12_prereg.py -> out/g_conf_prereg.json (written once; a second call only verifies the hashes)"""
import json, os, sys, glob, hashlib, datetime
H = os.path.dirname(os.path.abspath(__file__)) + "/"; F = H + "out/g_conf_prereg.json"
sha = lambda p: hashlib.sha256(open(H + p, "rb").read()).hexdigest()
FILES = ["g20_loop.py", "g10_build.py", "g11_build_confirm.py", "g32_conf_report.py", "d10_eval.py", "suite_gpool.json", "suite_gconf.json", "out/g_types.json", "out/g_conf_types.json", "out/g_pool_base.json"]
P = dict(
    written=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
    status_of_earlier_runs="Every run g_* (seeds 0, 1; evaluated on suite_gtest.json, TEST entities) is DEVELOPMENT: the per-type results of its rounds 1-2 were read before the arms DEFU, BALU and HBOS were written. No claim rests on them.",
    setting="Label-release budget on a precomputed bank: the 14,439 pool questions were all answered by the cohort beforehand; an arm decides which answers are released for training (one unit each). The budget counts released answers only. It does not count the cost of estimating the bank, questions the cohort could not answer, or the model's closed-book pass over the whole pool after each round (reported separately as inference cost).",
    confirmatory_test="suite_gconf.json: validation entities (36 entities, 26 clusters) never trained on or evaluated by any acquisition run, never in the pool. Types frozen from out/g_types.json; scored types = at least 25 directional questions (out/g_conf_types.json).",
    grid=dict(arms=["PROP", "BAL", "DEF", "ONE", "DEFU", "BALU", "HBOS"], seeds=[2, 3, 4], rounds=4, batch=300, steps=300,
              rule="Every arm x seed x round of this grid is run with `g20_loop.py --conf`. No arm, seed or round is added, dropped or changed after this file is written. A crashed run is repeated with the same arm and seed. Nothing is reported until the grid is complete."),
    arms=dict(PROP="questions drawn uniformly from the pool (types in proportion to the pool)", BAL="the same number of questions for every type",
              DEF="allocation across types by squared estimated error, 20% floor, test-then-train, re-diagnosed after each round",
              ONE="as DEF with the errors of the untrained model only; in --conf mode with the same discounting of earlier counts as DEF, so DEF minus ONE isolates the re-diagnosis",
              DEFU="DEF across types; within a type, draws weighted by the gap between the model's belief and the released evidence per option label",
              BALU="BAL across types; the same within-type draw as DEFU",
              HBOS="heuristic that borrows two SIGNALS of HBO (output-layer gradient norm across types, perplexity ratio within types). It is not HBO: no actor networks, no difficulty groups, no online update inside one training run. No claim about HBO itself follows from this arm."),
    primary_metric="Forced choice between the two directions on directional questions, macro-averaged over the scored types of the confirmatory test, then averaged over rounds 1-4 (the budget curve at 300, 600, 900 and 1,200 released answers). Per arm: mean over the three seeds.",
    primary_comparisons=["BALU - BAL", "DEFU - BAL", "DEF - BAL", "HBOS - BAL"],
    decision_rule="Two-sided bootstrap p-values (2,000 draws; validation clusters resampled, a question weighted by the product of the multiplicities of its distinct clusters; training seeds resampled within each arm in the same draw), Holm correction over the four primary comparisons at 0.05. A comparison counts as supported only if its Holm-adjusted p is below 0.05. If none is supported the paper states that deficit-guided allocation did not beat equal allocation across types.",
    secondary=["BAL - PROP", "DEF - ONE", "DEFU - DEF", "every arm at round 4 alone", "three-option accuracy", "per-type values"],
    exploratory="The regression of a type's accuracy on the number of questions an arm gave it (g31_dose.py) is an exploratory association on adaptively chosen allocations. It is not a randomised dose experiment and is not used for any claim. Rounds of one run are not treated as independent.",
    label_control="For every arm whose primary comparison is supported, the same selected questions are trained with answers permuted across entities inside (type, option set) (arm DEFPERM logic) with the same three seeds, after the grid is complete; reported next to the gain.",
    hashes={f: None for f in FILES})
if os.path.exists(F):
    old = json.load(open(F)); bad = [f for f, h in old["hashes"].items() if sha(f) != h]; print("pre-registration of", old["written"], "| files changed since:", bad or "none"); sys.exit(1 if bad else 0)
done = glob.glob(H + "out/gc_*"); assert not done, f"confirmatory outputs already exist: {done[:3]}"
P["hashes"] = {f: sha(f) for f in FILES}; json.dump(P, open(F, "w"), indent=1); os.chmod(F, 0o444); print("written", F)
