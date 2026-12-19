#!/usr/bin/env python3
"""Pre-registration of the small-budget acquisition experiment (2026-12-12). Written BEFORE any run of it exists and before any score of the first confirmatory
grid (gc_*) was computed: the script refuses to write when an output out/gs_* exists or when the report of the first grid (out/g_conf_report.json) exists.
Usage: python g13_prereg_small.py -> out/g_small_prereg.json (written once; a second call only verifies the hashes)"""
import json, os, sys, glob, hashlib, datetime
H = os.path.dirname(os.path.abspath(__file__)) + "/"; F = H + "out/g_small_prereg.json"
sha = lambda p: hashlib.sha256(open(H + p, "rb").read()).hexdigest()
FILES = ["g21_loop_small.py", "g20_loop.py", "g34_small_report.py", "g32_conf_report.py", "d10_eval.py", "evalguard.py", "suite_gpool.json", "suite_gconf.json", "out/g_types.json", "out/g_conf_types.json", "out/g_pool_base.json"]
P = dict(
    written=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
    motivation="Development runs only (g_*, seeds 0 and 1, test entities): the arms close in on each other once several hundred answers are released, so a selection rule can matter mostly at small budgets. This experiment was requested on 2026-12-12. Development results are not evidence.",
    relation_to_first_grid="Second pre-registered experiment on the same confirmatory test (suite_gconf.json, validation entities). At the time of writing the first grid (gc_*, out/g_conf_prereg.json) was still running, 58 of its 84 evaluations existed, and no score of any gc_* output had been computed or read (g32_conf_report.py prints nothing before the grid is complete; out/g_conf_report.json did not exist). The two experiments are separate families for the Holm correction; both are reported whatever their outcome.",
    setting="Label-release budget on a precomputed bank, as in the first grid: an arm decides which of the 14,439 pool answers are released for training, one unit each. Here 60 answers per round for 5 rounds (60, 120, 180, 240, 300 released answers).",
    loop="g21_loop_small.py = the code of g20_loop.py with three substitutions and fixed arguments: prefix gs_ and the confirmatory test; the diagnosis is updated every 15 released answers (not 30); the training steps of a round equal the number of answers released so far (batch 32, about 32 passes per question in every round; a model is trained from the untrained weights in every round); 5 rounds of 60.",
    grid=dict(arms=["PROP", "BAL", "DEF", "BALU", "DEFU", "HBOS"], seeds=[2, 3, 4], rounds=5, batch=60, steps="released answers so far",
              rule="Every arm x seed x round of this grid is run with g21_loop_small.py. No arm, seed or round is added, dropped or changed after this file is written. A crashed or stopped run is repeated with the same arm and seed. Nothing is reported until the grid is complete (90 evaluations)."),
    arms=dict(PROP="questions drawn uniformly from the pool (types in proportion to the pool)", BAL="the same number of questions for every type",
              DEF="allocation across types by squared estimated error, 20% floor, test-then-train, re-diagnosed after each round",
              BALU="BAL across types; within a type, draws weighted by the gap between the model's belief and the released evidence per option label",
              DEFU="DEF across types; the same within-type draw as BALU",
              HBOS="heuristic that borrows two SIGNALS of HBO (output-layer gradient norm across types, perplexity ratio within types). It is not HBO: no actor networks, no difficulty groups, no online update inside one training run. No claim about HBO itself follows from this arm."),
    primary_metric="Forced choice between the two directions on directional questions, macro-averaged over the scored types of the confirmatory test, then averaged over rounds 1-5 (the budget curve from 60 to 300 released answers). Per arm: mean over the three seeds.",
    primary_comparisons=["BALU - BAL", "DEFU - BAL", "DEF - BAL", "HBOS - BAL"],
    decision_rule="Two-sided bootstrap p-values (2,000 draws; validation clusters resampled, a question weighted by the product of the multiplicities of its distinct clusters; training seeds resampled within each arm in the same draw), Holm correction over the four primary comparisons at 0.05. A comparison counts as supported only if its Holm-adjusted p is below 0.05. If none is supported the paper states that, at budgets of 60 to 300 answers, no selection rule beat equal allocation across types.",
    secondary=["BAL - PROP", "DEFU - DEF", "every primary comparison at round 1 alone (60 answers) and at the last round alone (300 answers)", "three-option accuracy", "per-type values"],
    known_limits="Three seeds per arm. In the development runs two seeds of one arm differed by up to 5 points at 300 answers, so differences of 1 to 2 points cannot be detected by this grid. The answers of round 1 are chosen from the untrained model's closed-book pass over the pool (out/g_pool_base.json), which is shared by all runs.",
    label_control="For every arm whose primary comparison is supported, the questions it selected are trained with answers permuted across entities inside (type, option set) (arm DEFPERM logic of g20_loop.py) with the same three seeds, after the grid is complete; reported next to the gain.",
    hashes={f: None for f in FILES})
if os.path.exists(F):
    old = json.load(open(F)); bad = [f for f, h in old["hashes"].items() if sha(f) != h]; print("pre-registration of", old["written"], "| files changed since:", bad or "none"); sys.exit(1 if bad else 0)
done = glob.glob(H + "out/gs_*"); assert not done, f"small-budget outputs already exist: {done[:3]}"
assert not os.path.exists(H + "out/g_conf_report.json"), "the report of the first grid already exists"
n_gc = len(glob.glob(H + "out/gc_*_r?_test.json")); P["first_grid_evaluations_present_when_written"] = n_gc
P["relation_to_first_grid"] = P["relation_to_first_grid"].replace("58 of its 84", f"{n_gc} of its 84")
P["hashes"] = {f: sha(f) for f in FILES}; json.dump(P, open(F, "w"), indent=1); os.chmod(F, 0o444); print("written", F, "| first-grid evaluations present:", n_gc)
