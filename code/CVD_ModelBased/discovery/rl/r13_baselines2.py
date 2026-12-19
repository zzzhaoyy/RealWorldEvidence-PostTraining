#!/usr/bin/env python3
"""RL trial v2 — model-free reference policies on the rebuilt task (no language model, no data access).
  random; target_mean (rank targets by their mean reward over training entities); text_ridge (ridge on family + target + entity-kind tokens, trained on training entities); no_budget_formula; oracle.
Usage: python rl/r13_baselines2.py [menus=6]  ->  out/rl/baselines_v2_<split>.json"""
import sys, os, json, random, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rlenv2 as R
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
NM = int(sys.argv[1]) if len(sys.argv) > 1 else 6; T = R.table()
feat = lambda x, c: f"{c['fam']} {c['fam']}_{c['target']} {c['target']} {x['kind']} {c['fam']}_{x['entity']} {x['entity']}"
tr = [(feat(x, c), c["fam"], c["target"], c["r1"]) for x in T.values() if x["split"] == "train" for c in x["cands"]]
tm = collections.defaultdict(list)
for _, f, t, r in tr: tm[(f, t)].append(r)
tmean = {k: float(np.mean(v)) for k, v in tm.items()}
vec = TfidfVectorizer(min_df=2, token_pattern=r"\S+"); ridge = Ridge(alpha=3.0).fit(vec.fit_transform([a for a, _, _, _ in tr]), [r for _, _, _, r in tr])
for split in ("val", "test"):
    tasks = R.make_tasks(split, NM, seed=100); B = R.baselines(tasks); rnd = random.Random(1); a, b = [], []
    for t in tasks:
        x = T[t["pid"]]; k = t["menu"]["k"]; n = len(t["targets"])
        a.append(R.value(sorted(range(n), key=lambda i: (-tmean.get((t["fam"], t["targets"][i]), 0.0), rnd.random()))[:k], t["menu"]))
        pr = ridge.predict(vec.transform([feat(x, dict(fam=t["fam"], target=y)) for y in t["targets"]])); b.append(R.value(list(np.argsort(-pr)[:k]), t["menu"]))
    B["target_mean"] = a; B["text_ridge"] = b; cl = [t["cluster"] for t in tasks]
    json.dump(dict(tids=[t["tid"] for t in tasks], clusters=cl, fams=[t["fam"] for t in tasks], values=B), open(R.OUT + f"baselines_{R.TAG}{split}.json", "w"))
    print(f"\n== {split}: {len(tasks)} tasks, {len(set(t['pid'] for t in tasks))} entities | mean episode reward")
    for k in ("random", "target_mean", "text_ridge", "no_budget_formula", "oracle"):
        d, lo, hi = R.boot(B[k], B["random"], cl); print(f"   {k:18s} {np.mean(B[k]):6.3f}   vs random {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    fams = sorted(set(t["fam"] for t in tasks))
    print("   by family (tasks | menu size | budget | random | ridge | oracle):")
    for f in fams:
        ix = [i for i, t in enumerate(tasks) if t["fam"] == f]; print(f"     {f}: {len(ix):3d} | {np.mean([len(tasks[i]['targets']) for i in ix]):4.1f} | {np.mean([tasks[i]['menu']['k'] for i in ix]):.1f} | {np.mean([B['random'][i] for i in ix]):.3f} | {np.mean([B['text_ridge'][i] for i in ix]):.3f} | {np.mean([B['oracle'][i] for i in ix]):.3f}")
