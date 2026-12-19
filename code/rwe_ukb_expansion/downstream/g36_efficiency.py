#!/usr/bin/env python3
"""Answer-efficiency reference (written 2026-12-13, after both pre-registered grids were complete and reported; NOT pre-registered, descriptive).
Same score as g32_conf_report.py: forced choice between the two directions (both option orders added) on directional questions of the confirmatory
test, macro over the scored types. References: the untrained model (gr_BASE_test) and the model trained on all 14,439 pool answers
(gr_FULL_s2..4_test, g22_fullpool_ref.py). For an arm at n released answers: share = (score - untrained) / (full pool - untrained).
Intervals: validation clusters resampled (weight = product of the multiplicities of a question's distinct clusters), seeds averaged.
Usage: python g36_efficiency.py -> out/g_efficiency.json"""
import json, os, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"
S = json.load(open(H + "suite_gconf.json")); TYPES = json.load(open(H + "out/g_conf_types.json"))["scored_types"]; ID = {x["id"]: i for i, x in enumerate(S)}; N = len(S)
gold = np.array([x["gold"] for x in S]); tix = {t: k for k, t in enumerate(TYPES)}; typ = np.array([tix.get(x["meta"]["type"], -1) for x in S]); dirm = (gold != 2) & (typ >= 0)
CL = [x["meta"]["clusters"] for x in S]; names = sorted({c for cs in CL for c in cs}); cx = {c: i for i, c in enumerate(names)}; C = len(names)
c1 = np.array([cx[cs[0]] for cs in CL]); c2 = np.array([cx[cs[1]] if len(cs) == 2 else -1 for cs in CL])
def load(name):
    d = json.load(open(H + f"out/{name}.json")); fc = np.zeros(N); seen = np.zeros(N, bool)
    for id_, s0 in zip(d["ids"], d["s0"]):
        i = ID[id_]; v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); fc[i] = float(int(v[:2].argmax()) == gold[i]); seen[i] = True
    assert seen.all(), name; return fc
TM = np.stack([(typ == k) & dirm for k in range(len(TYPES))]).astype(float)
def macro(c, w): return 100 * float(np.mean((TM * w) @ c / np.maximum((TM * w).sum(1), 1e-12)))
rng = np.random.default_rng(0); NB = 2000; ONE = np.ones(N)
def wdraw(): b = np.bincount(rng.integers(0, C, C), minlength=C).astype(float); return b[c1] * np.where(c2 >= 0, b[np.maximum(c2, 0)], 1.0)
W = [wdraw() for _ in range(NB)]; SEEDS = (2, 3, 4)
def stat(cs):
    """mean over seeds of the macro score: point and bootstrap vector"""
    return float(np.mean([macro(c, ONE) for c in cs])), np.array([np.mean([macro(c, w) for c in cs]) for w in W])
base = stat([load("gr_BASE_test")]); full = stat([load(f"gr_FULL_s{s}_test") for s in SEEDS])
ci = lambda v: [round(float(np.percentile(v, 2.5)), 1), round(float(np.percentile(v, 97.5)), 1)]
R = dict(note="descriptive, not pre-registered; written after both grids were reported", questions=int(dirm.sum()), types=len(TYPES), clusters=C,
         untrained=dict(score=round(base[0], 1), ci=ci(base[1])), full_pool=dict(score=round(full[0], 1), ci=ci(full[1]), answers=14439, steps=903,
         by_seed={s: round(macro(load(f"gr_FULL_s{s}_test"), ONE), 1) for s in SEEDS}), rows=[])
print(f"untrained {base[0]:.1f} {ci(base[1])} | full pool (14,439 answers) {full[0]:.1f} {ci(full[1])} by seed {R['full_pool']['by_seed']}")
GRIDS = (("gs", "small budget (steps = answers)", 60, 5), ("gc", "first grid (300 steps per round)", 300, 4))
for pre, label, step, rounds in GRIDS:
    for arm in ("PROP", "BAL"):
        for r in range(1, rounds + 1):
            a = stat([load(f"{pre}_{arm}_s{s}_r{r}_test") for s in SEEDS]); sh = 100 * (a[0] - base[0]) / (full[0] - base[0]); shv = 100 * (a[1] - base[1]) / (full[1] - base[1])
            row = dict(grid=label, arm=arm, answers=step * r, score=round(a[0], 1), share_of_full_pool_gain_pct=round(sh, 1), share_ci=ci(shv), full_minus_arm=round(full[0] - a[0], 1), full_minus_arm_ci=ci(full[1] - a[1]))
            R["rows"].append(row); print(f"  {pre} {arm:4s} n={step * r:5d}  score {a[0]:5.1f}  share of full-pool gain {sh:5.1f}% {ci(shv)}  full - arm {full[0] - a[0]:+5.1f} {ci(full[1] - a[1])}")
json.dump(R, open(H + "out/g_efficiency.json", "w"), indent=1)
