#!/usr/bin/env python3
"""MIMIC-IV, step 3 — clusters of related conditions and the split of the conditions into train / val / test. No patient data (reads grid.json, nodes.json).
Cluster: conditions of one phecode family (same integer code) always go together; two families are merged when any pair of their conditions has near-identical comorbidity profiles (correlation of the log odds ratios in fold D >= 0.90
over the targets both have). Clusters are assigned to train / val / test (50 / 20 / 30 %) within each chapter, so that a condition named in an evaluation question is never related to one named in training.
Usage: python mimic/m12_split.py  ->  out/mimic/split.json  {node: {name, category, cluster, split}}"""
import os, json, random, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.dirname(HERE), "out", "mimic") + "/"
N = json.load(open(OUT + "nodes.json")); G = json.load(open(OUT + "grid.json")); nodes = [n for n in N if isinstance(N[n]["category"], str)]; ix = {n: i for i, n in enumerate(nodes)}
L = np.full((len(nodes), len(nodes)), np.nan)
for e in G["COM"]:
    for t, c in G["COM"][e].items():
        if "D" in c: L[ix[e], ix[t]] = c["D"][0]
par = {n: N[n]["family"] for n in nodes}
def find(x):
    while par.get(x, x) != x: x = par[x]
    return x
merged = []
for i in range(len(nodes)):
    for j in range(i + 1, len(nodes)):
        m = ~np.isnan(L[i]) & ~np.isnan(L[j])
        if m.sum() >= 30 and np.corrcoef(L[i][m], L[j][m])[0, 1] >= 0.90:
            a, b = find(N[nodes[i]]["family"]), find(N[nodes[j]]["family"])
            if a != b: par[b] = a; merged.append((N[nodes[i]]["name"], N[nodes[j]]["name"]))
clus = {n: find(N[n]["family"]) for n in nodes}; by = collections.defaultdict(list)
for n in nodes: by[clus[n]].append(n)
chap = collections.defaultdict(list)
for c, ms in by.items(): chap[collections.Counter(N[m]["category"] for m in ms).most_common(1)[0][0]].append(c)
split = {}; rnd = random.Random(20261129)
for k in sorted(chap):
    cs = sorted(chap[k]); rnd.shuffle(cs)
    for r, c in enumerate(cs): u = (r + rnd.random()) / len(cs); split[c] = "train" if u < 0.50 else "val" if u < 0.70 else "test"
S = {n: dict(name=N[n]["name"], category=N[n]["category"], cluster="K" + clus[n], split=split[clus[n]]) for n in nodes}; json.dump(S, open(OUT + "split.json", "w"), indent=1)
print("conditions", len(nodes), "| clusters", len(by), "| families merged by profile:", merged)
for s in ("train", "val", "test"): print(f"  {s}: {sum(v['split'] == s for v in S.values())} conditions in {len({v['cluster'] for v in S.values() if v['split'] == s})} clusters | e.g. {[v['name'] for v in S.values() if v['split'] == s][:9]}")
# plausibility of the grid: a few well-known pairs (pooled over the three folds)
nm = {v["name"]: n for n, v in S.items()}
def show(kind, e, t):
    c = G[kind].get(nm.get(e, ""), {}).get(nm.get(t, t), None)
    if not c or len(c) < 3: print(f"   {kind} {e} -> {t}: not released"); return
    w = [1 / c[f][1] ** 2 for f in ("D", "H1", "H2")]; m = sum(wi * c[f][0] for wi, f in zip(w, ("D", "H1", "H2"))) / sum(w); print(f"   {kind} {e} -> {t}: ratio {np.exp(m):.2f} (per fold {[round(float(np.exp(c[f][0])), 2) for f in ('D', 'H1', 'H2')]})")
for k, e, t in (("COM", "Type 2 diabetes", "Chronic renal failure [CKD]"), ("COM", "Atrial fibrillation and flutter", "Congestive heart failure (CHF) NOS"), ("CRS", "Type 2 diabetes", "Chronic renal failure [CKD]"), ("CRS", "Essential hypertension", "Atrial fibrillation and flutter"),
                ("CRS", "Obesity", "Sleep apnea"), ("CRS", "Chronic renal failure [CKD]", "Congestive heart failure (CHF) NOS"), ("MRT", "Secondary malignant neoplasm", "death_1y"), ("MRT", "Essential hypertension", "death_1y"), ("MRT", "Hyperlipidemia", "death_1y"), ("MRT", "Congestive heart failure (CHF) NOS", "death_1y")): show(k, e, t)
print("names containing 'heart failure' / 'diabetes' / 'renal':", [v["name"] for v in S.values() if any(w in v["name"].lower() for w in ("heart failure", "diabetes", "renal", "malignan"))][:30])
