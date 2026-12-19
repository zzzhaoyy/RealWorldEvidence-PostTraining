#!/usr/bin/env python3
"""RL feasibility trial — what a policy must beat. All on the offline table, no language model, no data access.
  random            K random candidates
  shape             rank candidates by the mean reward of their shape (form | estimate type | dimension) on the training entities
  text_ridge        ridge regression on TF-IDF of the candidate text (trained on the training entities) predicting the reward; top K
  no_budget_formula compute the whole menu (M instead of K): what the formula gets without a budget
  oracle            best set in hindsight
Usage: python rl/r03_baselines.py [menus=6]  ->  out/rl/baselines_<split>.json"""
import sys, os, json, random, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rlenv as R
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
NM = int(sys.argv[1]) if len(sys.argv) > 1 else 6; T = R.table()
tr = [(R.render(c["claim"]), c["key"], c["r"]) for x in T.values() if x["split"] == "train" for c in x["cands"]]
by = collections.defaultdict(list)
for _, k, r in tr: by[k].append(r)
shape = {k: float(np.mean(v)) for k, v in by.items()}; g = float(np.mean([r for _, _, r in tr]))
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, token_pattern=r"[A-Za-z_][A-Za-z_0-9]*|[<>=]+"); X = vec.fit_transform([k + " " + t for t, k, _ in tr]); ridge = Ridge(alpha=3.0).fit(X, [r for _, _, r in tr])
print("training candidates", len(tr), "| mean reward of one candidate", round(g, 3), "| shapes:", {k: round(v, 2) for k, v in sorted(shape.items(), key=lambda x: -x[1])})
for split in ("val", "test"):
    tasks = R.make_tasks(split, NM, seed=100); B = R.baselines(tasks); rnd = random.Random(1); sh, tx = [], []
    for t in tasks:
        cs = [T[t["pid"]]["cands"][i] for i in t["idx"]]; k = min(R.K, len(cs))
        sh.append(R.value(sorted(range(len(cs)), key=lambda i: (-shape.get(cs[i]["key"], g), rnd.random()))[:k], t["menu"]))
        pr = ridge.predict(vec.transform([c["key"] + " " + R.render(c["claim"]) for c in cs])); tx.append(R.value(list(np.argsort(-pr)[:k]), t["menu"]))
    B["shape"] = sh; B["text_ridge"] = tx; cl = [t["cluster"] for t in tasks]
    json.dump(dict(tids=[t["tid"] for t in tasks], clusters=cl, values=B), open(R.OUT + f"baselines_{split}.json", "w"))
    print(f"\n== {split}: {len(tasks)} tasks, {len(set(t['pid'] for t in tasks))} entities, {len(set(cl))} clusters | mean episode reward")
    for k in ("random", "shape", "text_ridge", "no_budget_formula", "oracle"):
        d, lo, hi = R.boot(B[k], B["random"], cl); print(f"   {k:18s} {np.mean(B[k]):6.2f}   vs random {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
