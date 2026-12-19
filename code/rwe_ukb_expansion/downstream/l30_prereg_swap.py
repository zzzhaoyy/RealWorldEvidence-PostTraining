#!/usr/bin/env python3
"""Pre-registration of the replication on swapped entities (2026-12-16). First call writes out/l_swap_prereg.json, refused if any l_<arm>_s* file exists; later calls verify the hashes."""
import json, os, sys, glob, hashlib, datetime
H = os.path.dirname(os.path.abspath(__file__)) + "/"; F = H + "out/l_swap_prereg.json"; sha = lambda p: hashlib.sha256(open(H + p, "rb").read()).hexdigest()
FILES = ["l10_swap_closure.py", "l20_swap_run.py", "l22_swap_report.py", "k20_peg_core.py", "k31_train.py", "d10_eval.py", "evalguard.py", "out/l_closure.json", "out/g_types.json", "suite_gpool.json", "suite_gconf.json", "suite_gtest.json", "out/k_peg_report_core.json", "out/g_pool_base.json"]
P = dict(written=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
    motivation="The first experiment (out/k_peg_report_core.json, read 2026-12-16 05:02) supports none of its three primary comparisons after Holm correction. Where to write has no effect. What to learn gives +2.09 [0.47, 3.31], p 0.019, 0.057 after correction, positive in all ten pairs of runs. This experiment asks that one question again on entities that were never a test set.",
    design="l20_swap_run.py. Roles of the entities exchanged: questions written from the released effects of the 75 former validation and test entities, tested on 9,812 directional pool questions about the 93 former training entities (76 clusters, no cluster on both sides). H hard answer letter, E belief of the evidence, C letter plus direction term only where the letter names a direction. The three models of a seed see the same 3,600 questions, 450 steps, seeds 60 to 64, 15 runs.",
    known_before="The dry run showed that the belief over the three answers is almost certain on pairs the rule decides (mean largest share 0.99). E therefore differs from H in the direction term, not in softer letters. The control was changed from certain targets to C for this reason, before any run.",
    primary="E minus H, forced choice between the two directions, macro over question types with at least 25 directional questions. Two-sided bootstrap over entity clusters and seeds, 2,000 draws, supported with p < 0.05 and a positive value. One comparison.",
    secondary=["E minus C: information a hard label discards (direction of 'no clear difference' pairs)", "C minus H: extra weight on directions", "by operator, by kind of unseen entity, pooled over questions, nll, acc3", "inverse-variance mean with the first estimate"],
    expectation="Written before any run. E minus H +1 to +3. E minus C positive and larger than C minus H. Three-option accuracy about equal.",
    rule="No arm, seed or setting is added, dropped or changed. A crashed or cut run is repeated with the same arguments. No score is read before all 15 evaluations exist.",
    known_limits=["The 93 entities were the training set of all earlier experiments and their questions were used as a pool for selection rules, but no model trained with the evidence target was scored on them.", "Fewer training entities (75, 52 clusters) than in the first experiment.", "Same cohort, so this is a replication over entities and not over cohorts.", "The direction term trains what forced choice measures, which C separates only in part."])
if os.path.exists(F):
    o = json.load(open(F)); bad = [f for f, h in o["hashes"].items() if sha(f) != h]; print("pre-registration of", o["written"], "| files changed since:", bad or "none"); sys.exit(1 if bad else 0)
ex = [q for a in "HEC" for d in ("out", "train", "runs") for q in glob.glob(H + f"{d}/l_{a}_s*")]
if ex: print("REFUSED:", ex[:4]); sys.exit(2)
P["hashes"] = {f: sha(f) for f in FILES}; json.dump(P, open(F, "w"), indent=1); os.chmod(F, 0o444); print("written", F, P["written"])
