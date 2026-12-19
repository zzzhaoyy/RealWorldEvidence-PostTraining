#!/usr/bin/env python3
"""Descriptive, 2026-12-15: accuracy on questions about UNSEEN diseases, drugs and genes apart, from runs that were already reported (no gv_* run is read).
Validation entities (suite_gconf): untrained, gc_BAL at 300 to 1,200 answers (300 steps), whole pool (903 steps). Score: forced choice, mean over the question types of a kind
with at least 20 directional questions; entity clusters resampled (2,000 draws). Entity-blind rule = commonest winner in the pool. Aggregates only."""
import json, collections, importlib.util, numpy as np
sp = importlib.util.spec_from_file_location("g80", "g80_depth_run.py"); g = importlib.util.module_from_spec(sp); sp.loader.exec_module(g)
C = json.load(open("suite_gconf.json")); ID = {x["id"]: i for i, x in enumerate(C)}; N = len(C); gold = np.array([x["gold"] for x in C]); ty = np.array([x["meta"]["type"] for x in C])
EN = [g.ents(x["id"], x["meta"]["type"]) for x in C]; trn = {e for es in g.ENT for e in es}; assert not any(e in trn for es in EN for e in es), "a test entity was trained on"
kd = np.array([g.kind[es[0]] for es in EN]); assert all(len({g.kind[e] for e in es}) == 1 for es in EN)
cl = [x["meta"]["clusters"] for x in C]; nm = sorted({c for c_ in cl for c in c_}); ix = {c: i for i, c in enumerate(nm)}; c1 = np.array([ix[c[0]] for c in cl]); c2 = np.array([ix[c[1]] if len(c) == 2 else -1 for c in cl])
def load(n):
    d = json.load(open(f"out/{n}.json")); o = np.zeros(N)
    for i, s in zip(d["ids"], d["s0"]): o[ID[i]] = int((np.array(s[:3]) + np.array(d["s1"][i][:3]))[:2].argmax()) == gold[ID[i]]
    return o
def opts(x): L = x["messages"][1]["content"].split("\n\nOptions:\n", 1)[1].split("\n\n")[0].split("\n"); return [L[0][3:], L[1][3:]]
win = collections.defaultdict(collections.Counter)
for x in g.POOL:
    if x["gold"] != 2: o = opts(x); win[(x["meta"]["type"], tuple(sorted(o)))][o[x["gold"]]] += 1
def blind(x): o = opts(x); c = win[(x["meta"]["type"], tuple(sorted(o)))]; return .5 if x["gold"] == 2 or c[o[0]] == c[o[1]] else float((0 if c[o[0]] > c[o[1]] else 1) == x["gold"])
M = {"untrained": ["gr_BASE_test"], **{f"{300*r} answers": [f"gc_BAL_s{s}_r{r}_test" for s in (2, 3, 4)] for r in (1, 2, 4)}, "14,439 answers": [f"gr_FULL_s{s}_test" for s in (2, 3, 4)]}
F = {k: np.mean([load(n) for n in v], 0) for k, v in M.items()}; F["entity-blind rule"] = np.array([blind(x) for x in C]); rng = np.random.default_rng(0)
W = [b[c1] * np.where(c2 >= 0, b[np.maximum(c2, 0)], 1.) for b in (np.bincount(rng.integers(0, len(nm), len(nm)), minlength=len(nm)).astype(float) for _ in range(2000))]; R = {}
for k, lab in (("cond", "disease"), ("drug", "drug"), ("gene", "gene")):
    ms = [(ty == t) & (kd == k) & (gold != 2) for t in sorted(set(ty))]; ms = [m for m in ms if m.sum() >= 20]
    sc = lambda f, w: 100 * float(np.nanmean([(w[m] * f[m]).sum() / w[m].sum() if w[m].sum() else np.nan for m in ms])); ci = lambda v: [round(float(x), 1) for x in np.nanpercentile(v, [2.5, 97.5])]
    r = dict(entities=len({e for i in np.where(np.any(ms, 0))[0] for e in EN[i]}), training_entities=len({e for e in trn if g.kind[e] == k}), questions=int(sum(m.sum() for m in ms)), types=len(ms))
    B = {a: np.array([sc(f, w) for w in W]) for a, f in F.items()}
    for a, f in F.items(): r[a] = [round(sc(f, np.ones(N)), 1), *ci(B[a])]
    for a, b in (("14,439 answers", "untrained"), ("14,439 answers", "1200 answers"), ("14,439 answers", "entity-blind rule")): r[f"{a} - {b}"] = [round(sc(F[a], np.ones(N)) - sc(F[b], np.ones(N)), 1), *ci(B[a] - B[b])]
    R[lab] = r; print(lab, json.dumps(r))
json.dump(R, open("out/h_kind_now.json", "w"), indent=1)
