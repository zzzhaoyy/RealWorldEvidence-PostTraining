#!/usr/bin/env python3
"""xp60 (exploratory, 2026-12-18): transfer BETWEEN QUESTION TYPES inside the bank, from the finished development loops (g_*, gs_* scored on test entities; gc_* on
validation entities; 300 to 1,200 answers; arms differ in how many answers each of the 27 types gets). A type = operator | wording | family.
  operator  row = one entity, pick the larger of two targets     col = one target, pick the stronger of two entities
            sgn = size class of one effect                       con = in which of two groups of people is one effect stronger
Unit: (model, test type). Outcome: forced-choice accuracy of that type on unseen entities. Predictors: log2(1 + number of training answers) of
  same type | same operator and family, other wording | same operator, other family | each OTHER operator in the same family | each other operator in other families
with test-type fixed effects. A coefficient = points of accuracy per doubling of that kind of training answer, the other counts held fixed.
Fitted per test operator. Intervals: runs resampled (1,000 draws; the rounds of a run stay together). Runs with permuted answers are left out.
Usage: python xp/xp60_type_transfer.py -> out/xp_type_transfer.json"""
import sys, os, json, glob, collections, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0]); import xp_common as X
H = X.H; OPS = ("row", "col", "sgn", "con"); OUT = {}
for u, sf in (("test", "suite_gtest.json"), ("val", "suite_gconf.json")):
    S = X.load_suite(sf); SID = {x["id"]: i for i, x in enumerate(S)}; gold = np.array([x["gold"] for x in S]); ty = np.array([x["meta"]["type"] for x in S]); types = sorted(set(ty)); D = gold != 2
    U = []      # (run tag, test type, accuracy, counts per training type)
    for ft in sorted(glob.glob(H + "out/g*_r?_test.json")):
        tag, r = os.path.basename(ft)[:-10].rsplit("_r", 1); fr = H + f"train/{tag}_r{r}.json"
        if "PERM" in tag or not os.path.exists(fr): continue
        d = json.load(open(ft))
        if d["ids"][0] not in SID: continue
        c = np.full(len(S), np.nan)
        for id_, s0 in zip(d["ids"], d["s0"]): i = SID[id_]; v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); c[i] = float(int(v[:2].argmax()) == gold[i])
        if np.isnan(c[D]).any(): continue
        n = collections.Counter(row["type"] for row in json.load(open(fr)))
        for t in types:
            m = D & (ty == t)
            if m.sum() >= 20: U.append((tag, t, 100 * c[m].mean(), n))
    tags = sorted({a for a, *_ in U}); res = {"models": len({(a, id(n)) for a, _, _, n in U}), "runs": len(tags)}; print(f"\n== {u} entities: {len(U)} (model, type) units, {len(tags)} runs")
    for J in OPS:
        UJ = [x for x in U if x[1].split("|")[0] == J]
        if not UJ: continue
        names = ["same type"] + (["same operator and family, other wording"] if J in ("row", "col") else []) + ["same operator, other family"] + [f"{I} in the same family" for I in OPS if I != J] + [f"{I} in other families" for I in OPS if I != J]
        def feats(t, n):
            op, pol, fam = t.split("|"); f = {k: 0 for k in names}
            for t2, k in n.items():
                o2, p2, f2 = t2.split("|")
                if t2 == t: f["same type"] += k
                elif o2 == op and f2 == fam: f["same operator and family, other wording"] += k
                elif o2 == op: f["same operator, other family"] += k
                elif f2 == fam: f[f"{o2} in the same family"] += k
                else: f[f"{o2} in other families"] += k
            return [np.log2(1 + f[k]) for k in names]
        tj = sorted({x[1] for x in UJ}); Xm = np.array([feats(t, n) + [float(t == q) for q in tj] for _, t, _, n in UJ]); y = np.array([a for _, _, a, _ in UJ]); g = np.array([tags.index(x[0]) for x in UJ])
        beta = np.linalg.lstsq(Xm, y, rcond=None)[0]; rng = np.random.default_rng(0); bs = []
        for _ in range(1000):
            pick = rng.integers(0, len(tags), len(tags)); ix = np.concatenate([np.where(g == p)[0] for p in pick]); bs.append(np.linalg.lstsq(Xm[ix], y[ix], rcond=None)[0])
        bs = np.array(bs); r = {k: dict(points_per_doubling=round(float(beta[i]), 2), ci=[round(float(v), 2) for v in np.percentile(bs[:, i], [2.5, 97.5])], mean_answers=round(float(np.mean(2 ** Xm[:, i] - 1)), 1)) for i, k in enumerate(names)}
        r["units"] = len(UJ); r["mean_accuracy"] = round(float(y.mean()), 1); res[J] = r; print(f" test operator {J}: {len(UJ)} units, mean accuracy {y.mean():.1f}")
        for k in names: e = r[k]; star = "*" if e["ci"][0] > 0 or e["ci"][1] < 0 else " "; print(f"    {k:42s} {e['points_per_doubling']:+6.2f} [{e['ci'][0]:+6.2f}, {e['ci'][1]:+6.2f}] {star}  (mean answers {e['mean_answers']})")
    OUT[u] = res
json.dump(OUT, open(H + "out/xp_type_transfer.json", "w"), indent=1)
