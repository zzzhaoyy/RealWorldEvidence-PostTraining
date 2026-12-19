#!/usr/bin/env python3
"""Writes out/xp_prereg.json ONCE, before any xa_* / xb_* run exists: design, the exact training selections (hash per run), outcomes and predictions."""
import json, os, sys, hashlib, time, importlib.util
HX = os.path.dirname(os.path.abspath(__file__)) + "/"; H = os.path.dirname(HX[:-1]) + "/"; OUT = H + "out/xp_prereg.json"; assert not os.path.exists(OUT), "already written"
sys.argv = sys.argv[:1]; sp = importlib.util.spec_from_file_location("xp40", HX + "xp40_run.py"); r = importlib.util.module_from_spec(sp); sp.loader.exec_module(r)
import glob; assert not glob.glob(H + "out/xa_*") and not glob.glob(H + "out/xb_*") and not glob.glob(H + "runs/xa_*") and not glob.glob(H + "runs/xb_*"), "a run already exists"
h = lambda ids: hashlib.blake2b("|".join(ids).encode(), digest_size=8).hexdigest(); sel = {}
for a, exp in r.ARMS.items():
    for s in r.SEEDS[exp]: ix, info = (r.xa_select if exp == "xa" else r.xb_select)(a, s); sel[f"{exp}_{a}_s{s}"] = h([r.POOL[i]["id"] for i in ix])
fh = lambda f: hashlib.blake2b(open(f, "rb").read(), digest_size=8).hexdigest()
P = dict(written=time.strftime("%Y-%m-%d %H:%M:%S"), runner="xp/xp40_run.py", report="xp/xp42_report.py", files={f: fh(HX + f) for f in ("xp40_run.py", "xp42_report.py", "xp_common.py", "suite_xa.json", "suite_xb.json")}, selections=sel, answers=r.N, steps=r.STEPS,
    background="Found on existing runs before this file (xp20_template_agreement.py, 100 and 174 models, question and model fixed effects): a one-entity question about an unseen entity gains about 10 points when the training set holds the same template with the same answer from other entities and loses about 22 when the training answers go the other way (support minus contradict +31 and +32). Two-entity questions showed no dependence on the training set's composition in earlier grids (targets, neighbours, number of conditions).",
    xa=dict(arms=["TA", "TB"], seeds=list(r.SEEDS["xa"]), steerable_pairs=len(r.STEER), primary="validation entities, directional one-entity questions on steerable pairs: accuracy in the arm holding the question's own side minus the arm holding the other side; supported if the 95% interval lies above 0",
            prediction="+20 to +35 points (the natural experiment gave +31 to +32). Spillover on other one-entity questions and on two-entity questions within 2 points of 0.",
            secondary=["the same on test entities", "each side apart", "spillover on non-steered one-entity questions and on two-entity questions", "share of 'no clear difference' on steerable pairs whose answer is 'no clear difference'"]),
    xb=dict(arms=["LO", "HI", "MX"], seeds=list(r.SEEDS["xb"]), cut=r.CUT, low=sorted(r.LOW), high=sorted(r.HIGH),
            primary="validation conditions, directional two-condition questions whose two conditions lie in the same half of the level scale: P = 0.5 * [(HI - LO on pairs inside the high half) + (LO - HI on pairs inside the low half)]",
            prediction="If the model learns a read-out of what it already knows about a condition, P lies within 3 points of 0. If it interpolates between the levels of the training conditions, P is +5 or more. My guess: +1 to +4. For pairs with one condition in each half I guess MX minus the mean of LO and HI at +3 to +8, because LO and HI never saw such a pair. For single-effect questions I expect the arm to pass on its own answer distribution: LO says 'more than twice as high' less often than HI for the same unseen conditions.",
            secondary=["pairs with one condition in each half: MX minus mean of LO and HI", "all pairs", "Spearman of the implied level of unseen conditions with the cohort, per arm", "single-effect questions by the half of the unseen condition", "the same on test conditions"]),
    limits="Development-style exploration requested on 2026-12-17. Seeds limited by the GPU allocation ending 2026-12-18 04:56. If a run is missing at that time the experiment is reported as incomplete.")
json.dump(P, open(OUT, "w"), indent=1); print("written", OUT, P["written"], len(sel), "selections")
