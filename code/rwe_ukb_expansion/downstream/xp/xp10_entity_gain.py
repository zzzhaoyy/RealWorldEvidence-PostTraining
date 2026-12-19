#!/usr/bin/env python3
"""xp10 (exploratory, 2026-12-17): gain of every held-out entity under the full-pool training (gv_V14439, five seeds) against the untrained model.
Forced choice on directional questions, both option orders. Two-entity questions count for both entities. Output out/xp_entity_gain.json (aggregates per entity)."""
import sys, json, collections, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0]); import xp_common as X
SEEDS = [20, 21, 22, 23, 24]; OUT = {}
for u, sf, base, suf in (("val", "suite_gconf.json", "gr_BASE_test", "conf"), ("test", "suite_gtest.json", "g_test_base", "dev")):
    S = X.load_suite(sf); gold = np.array([x["gold"] for x in S]); D = gold != 2; op = np.array([x["meta"]["type"].split("|")[0] for x in S])
    b = (X.scores(base, S)[0] == gold).astype(float); T = np.array([(X.scores(f"gv_V14439_s{s}_{suf}", S)[0] == gold).astype(float) for s in SEEDS]); P = np.array([(X.scores(f"gv_P14439_s{s}_{suf}", S)[0] == gold).astype(float) for s in (20, 21, 22)])
    E = collections.defaultdict(list)
    for i, x in enumerate(S):
        if D[i]:
            for e in X.ents(x): E[e].append(i)
    rows = []
    for e, ix in E.items():
        ix = np.array(ix); r = dict(entity=e, split=u, n=len(ix), base=100 * b[ix].mean(), trained=100 * T[:, ix].mean(), perm=100 * P[:, ix].mean(), half_a=100 * T[:2][:, ix].mean(), half_b=100 * T[2:][:, ix].mean())
        for o in ("row", "col", "sgn", "con"):
            j = ix[op[ix] == o]; r[f"n_{o}"] = len(j); r[f"base_{o}"] = 100 * b[j].mean() if len(j) else None; r[f"trained_{o}"] = 100 * T[:, j].mean() if len(j) else None
        r["gain"] = r["trained"] - r["base"]; rows.append(r)
    OUT[u] = rows; g = np.array([r["gain"] for r in rows]); ga = np.array([r["half_a"] - r["base"] for r in rows]); gb = np.array([r["half_b"] - r["base"] for r in rows])
    print(f"\n== {u}: {len(rows)} entities, {int(D.sum())} directional questions | all questions: untrained {100*b[D].mean():.1f} trained {100*T[:,D].mean():.1f} permuted {100*P[:,D].mean():.1f}")
    print(f"   per-entity gain: mean {g.mean():+.1f}, sd {g.std():.1f}, min {g.min():+.1f}, max {g.max():+.1f}; entities with gain > +5: {(g>5).sum()}, within +-5: {(abs(g)<=5).sum()}, below -5: {(g<-5).sum()}")
    print(f"   seed split-half correlation of the per-entity gain: {np.corrcoef(ga, gb)[0,1]:.2f}; correlation of trained accuracy halves {np.corrcoef([r['half_a'] for r in rows],[r['half_b'] for r in rows])[0,1]:.2f}")
    print(f"   correlation gain vs untrained accuracy {np.corrcoef(g,[r['base'] for r in rows])[0,1]:.2f}; trained vs untrained accuracy {np.corrcoef([r['trained'] for r in rows],[r['base'] for r in rows])[0,1]:.2f}")
    for r in sorted(rows, key=lambda r: r["gain"]):
        f = lambda v: "  -  " if v is None else f"{v:5.1f}"
        print(f"   {r['entity'][:34]:34s} n {r['n']:4d}  {r['base']:5.1f} -> {r['trained']:5.1f} ({r['gain']:+5.1f}) perm {r['perm']:5.1f} | row {f(r['base_row'])}>{f(r['trained_row'])} col {f(r['base_col'])}>{f(r['trained_col'])} sgn {f(r['base_sgn'])}>{f(r['trained_sgn'])} con {f(r['base_con'])}>{f(r['trained_con'])}")
json.dump(OUT, open(X.H + "out/xp_entity_gain.json", "w"), indent=0)
