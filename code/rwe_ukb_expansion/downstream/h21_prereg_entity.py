#!/usr/bin/env python3
"""Pre-registration of extrapolation scaling (2026-12-15). Refuses to write when a gw_* file or any gv_* EVALUATION exists. A second call only verifies the hashes."""
import json, os, sys, glob, hashlib, datetime
H = os.path.dirname(os.path.abspath(__file__)) + "/"; F = H + "out/h_entity_prereg.json"
sha = lambda p: hashlib.sha256(open(p if p.startswith("/") else H + p, "rb").read()).hexdigest()
FILES = ["h20_entity_run.py", "h22_entity_report.py", "h10_scale_run.py", "d10_eval.py", "evalguard.py", "../cpt_focus_v1/why_cpt/train_ablation.py", "suite_gpool.json", "suite_gconf.json", "suite_gtest.json", "out/gr_BASE_test.json", "out/g_test_base.json", "/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json"]
P = dict(written=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
    motivation="2026-12-15: the scaling question is about extrapolation, whether questions about diseases, drugs and genes that were never trained on improve as the evidence grows.",
    hypothesis="H1 accuracy on unseen entities rises with the number of training entities when each brings its evidence. H2 at the same number of questions of every type it is higher when the questions cover more entities.",
    setting="903 steps for every run, as in h_scale_prereg.json. E arms keep all pool questions whose entities lie in 1/8, 1/4 or 1/2 of the training entities (8, 15, 30 of 60 diseases; 3, 6, 12 of 24 drug classes; 2, 2, 4 of 9 variants). M arms draw the same number of questions of every type from all training entities.",
    grid=dict(arms=["E8", "E4", "E2", "M8", "M4", "M2"], seeds=[30, 31, 32, 33, 34], runs=30, evaluations=60, rule="No arm, seed or setting is added, dropped or changed. A crashed run is repeated with the same arguments. Nothing is reported until all evaluations of this grid and of gv_* exist."),
    primary=["P1: E2 minus E8, mean over question types, validation and test entities pooled", "P2: M4 minus E4, same score", "Holm over the two, two-sided bootstrap p < 0.05 and a positive value."],
    secondary=["every arm and contrast for unseen diseases, drugs and genes apart", "gv_* contrasts and slope per doubling of answers by kind of unseen entity (registered here before any gv_* evaluation existed)"],
    expectation="Written before any run. P1 supported, +4 to +8. P2 uncertain, 0 to +3: two earlier grids at 600 answers found no effect of the number of training diseases.",
    known_limits="(1) In the E arms questions and entities grow together; only E against M separates them. (2) E4 and E8 have the same two variants. (3) 26 unseen drug classes but few questions (about 900) and 14 unseen variants (about 280 questions): intervals for drugs and genes will be wide and no claim per kind is primary. (4) The test entities served the development of earlier selection rules, not of this design; the validation entities are used for the eighth time.", hashes={})
if os.path.exists(F):
    o = json.load(open(F)); bad = [f for f, h in o["hashes"].items() if sha(f) != h]; print("pre-registration of", o["written"], "| files changed since:", bad or "none"); sys.exit(1 if bad else 0)
ex = [q for p in ("out/gw_*", "train/gw_*", "runs/gw_*", "out/gv_*_conf.json", "out/gv_*_dev.json") for q in glob.glob(H + p)]
if ex: print("REFUSED:", ex[:4]); sys.exit(2)
P["hashes"] = {f: sha(f) for f in FILES}; json.dump(P, open(F, "w"), indent=1); os.chmod(F, 0o444); print("written", F, P["written"])
