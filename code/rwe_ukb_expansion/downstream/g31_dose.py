#!/usr/bin/env python3
"""Deficit-guided evidence acquisition, step 4: which weaknesses can released answers buy off? (2026-12-12)
The arms of g20_loop.py ask for different numbers of questions of each type, at the same total budget. That is a dose-response experiment for free:
for each rule-defined type t, over all runs (arm x seed x round), regress the type's forced-choice accuracy on unseen test entities on
    log2(1 + n_t)   n_t = released answers of type t in the run's training set          -> 'own dose': points per doubling of the type's own questions
    round dummies   (the total budget of the run)                                        -> what every model of that budget has, whatever it asked for
A type whose own-dose slope is clearly positive is a weakness that buying its questions repairs; a flat slope means its accuracy comes from the other
questions (transfer) or cannot be bought at all. The label-control arm DEFPERM and the two-level arms DEFU / BALU (uneven draw inside a type) are left out. Slopes are also pooled by operator group (type fixed effects).
Intervals: runs resampled with replacement (2,000 draws). Aggregates only. Usage: python g31_dose.py -> out/g_dose.json"""
import json, os, glob, re, collections
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; T = json.load(open(H + "suite_gtest.json")); TYPES = json.load(open(H + "out/g_types.json"))["types"]
ID = {x["id"]: i for i, x in enumerate(T)}; N = len(T); gold = np.array([x["gold"] for x in T]); typ = np.array([TYPES.index(x["meta"]["type"]) for x in T]); dirm = gold != 2
MASK = [dirm & (typ == t) for t in range(len(TYPES))]
def acc_by_type(name):
    d = json.load(open(H + f"out/{name}.json")); c = np.zeros(N)
    for id_, s0 in zip(d["ids"], d["s0"]):
        i = ID[id_]; v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); c[i] = float(int(v[:2].argmax()) == gold[i])
    return np.array([100 * c[m].mean() for m in MASK])
RUNS = []
for f in sorted(glob.glob(H + "out/g_*_s*_r*_test.json")):
    m = re.match(r"g_([A-Z0-9]+)_s(\d+)_r(\d+)_test", os.path.basename(f)); arm, seed, r = m.group(1), int(m.group(2)), int(m.group(3))
    if arm in ("DEFPERM", "DEFU", "BALU", "HBOS"): continue   # DEFU / BALU do not draw evenly inside a type, so their counts mean something else
    sel = json.load(open(H + f"out/g_{arm}_s{seed}_sel.json"))["rounds"]
    if len(sel) < r: continue
    RUNS.append(dict(arm=arm, seed=seed, r=r, n=np.array([sel[r - 1]["cumulative"][t] for t in TYPES], float), acc=acc_by_type(os.path.basename(f)[:-5])))
base = acc_by_type("g_test_base"); R = sorted({x["r"] for x in RUNS}); print(f"{len(RUNS)} runs, rounds {R}, arms {sorted({x['arm'] for x in RUNS})}")
def slope(ix, types):
    """own-dose slope over runs ix and the given types, with round dummies and type fixed effects"""
    X, y = [], []
    for k in ix:
        x = RUNS[k]
        for j, t in enumerate(types):
            row = [np.log2(1 + x["n"][t])] + [float(x["r"] == q) for q in R] + [float(j == jj) for jj in range(1, len(types))]; X.append(row); y.append(x["acc"][t])
    b, *_ = np.linalg.lstsq(np.array(X), np.array(y), rcond=None); return float(b[0])
rng = np.random.default_rng(20261212); B = [rng.integers(len(RUNS), size=len(RUNS)) for _ in range(2000)]; ALL = list(range(len(RUNS)))
def est(types):
    s = slope(ALL, types); d = [slope(list(b), types) for b in B]; lo, hi = np.percentile(d, [2.5, 97.5]); return [round(s, 1), round(float(lo), 1), round(float(hi), 1)]
OPG = {"row|str": "one entity, stronger", "row|wk": "one entity, weaker", "col|str": "two entities, stronger", "col|wk": "two entities, weaker", "con|-": "effect modification", "sgn|-": "single effect"}
out = dict(runs=len(RUNS), rounds=R, types={}, groups={})
print(f"\n{'type':14s}{'untrained':>10s}{'n range':>12s}{'acc range':>14s}{'points per doubling of own questions':>40s}")
for t, name in enumerate(TYPES):
    n = [x["n"][t] for x in RUNS]; a = [x["acc"][t] for x in RUNS]; e = est([t]); out["types"][name] = dict(untrained=round(float(base[t]), 1), n_min=int(min(n)), n_max=int(max(n)), acc_min=round(min(a), 1), acc_max=round(max(a), 1), slope=e)
    print(f"{name:14s}{base[t]:10.1f}{int(min(n)):6d}-{int(max(n)):<5d}{min(a):7.1f}-{max(a):<6.1f}{e[0]:+12.1f} [{e[1]:+.1f}, {e[2]:+.1f}]" + ("   *" if e[1] > 0 else ""))
print("\npooled by operator group (type fixed effects):")
for k, lab in OPG.items():
    ts = [t for t, name in enumerate(TYPES) if name.startswith(k)]; e = est(ts); out["groups"][lab] = dict(types=len(ts), slope=e); print(f"  {lab:24s} {e[0]:+.1f} [{e[1]:+.1f}, {e[2]:+.1f}]")
e = est(list(range(len(TYPES)))); out["all"] = e; print(f"  {'all 27 types':24s} {e[0]:+.1f} [{e[1]:+.1f}, {e[2]:+.1f}]")
json.dump(out, open(H + "out/g_dose.json", "w"), indent=1)
