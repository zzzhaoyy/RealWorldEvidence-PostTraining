#!/usr/bin/env python3
"""Could the cohort's drug evidence speak to a public trial-outcome benchmark? (2026-12-17; descriptive, not pre-registered.)
CT Open (arXiv 2604.16742, public): one question = one registered outcome of one trial, experimental arm against comparator.
For every question: which of OUR drug classes is an arm (experimental or comparator intervention text), and which of OUR targets
(measurements and later diagnoses with an estimated effect) does the outcome measure name. Same surface-form lexicon as b10_bench_overlap.py.
  DRUG   an arm is one of our drug classes (TRAINDRUG: a training class)
  PAIR   an arm is one of our drug classes and the outcome names a target for which the cohort table has an estimated effect of that class
Output: out/b_trial_bench_overlap.json. Usage: python b12_trial_bench_overlap.py"""
import json, os, re, collections, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"
src = open(H + "b10_bench_overlap.py").read(); i0 = src.index("A = lambda s"); i1 = src.index("ENT = {T2[p]")
T2 = json.load(open(D + "out/rl/table2.json")); G = json.load(open(D + "out/rl/grid.json")); ns = dict(re=re); exec(src[i0:i1], ns); ALIAS, rx = ns["ALIAS"], ns["rx"]
ENT = {T2[p]["entity"]: (T2[p]["split"], T2[p]["kind"]) for p in T2}; base = lambda t: t[:-8] if t.endswith("_pslope6") else t
DRUG = {e for e, (s, k) in ENT.items() if k == "drug"}; TRAIN = {e for e in DRUG if ENT[e][0] == "train"}; TARGETS = {base(c["target"]) for p in G for c in G[p]}
PAIRS = {(T2[p]["entity"], base(c["target"])) for p in G for c in G[p]}; M = {e: rx(ALIAS[e]) for e in DRUG | TARGETS}
Q = pd.read_parquet("/path/to/cli_helpers/ctopen/c01_questions.parquet").fillna("")
rows = []
for r in Q.itertuples():
    arms = f"{r.exp_iv} | {r.cmp_iv}"; out = f"{r.measure}. {r.description}"; d = {e for e in DRUG if M[e](arms)}; t = {e for e in TARGETS if M[e](out)}; pr = {(a, b) for a in d for b in t if (a, b) in PAIRS}
    rows.append(dict(split=r.split, cat=r.cat, nct=r.nct, drug=sorted(d), train_drug=sorted(d & TRAIN), target=sorted(t), pair=sorted(pr), exp=r.exp_iv, cmp=r.cmp_iv, measure=r.measure, title=r.title, status=r.status, role=r.cmp_role))
R = pd.DataFrame(rows); R["test"] = R.split != "Train"; OUT = dict(lexicon=dict(drug_classes=len(DRUG), training_drug_classes=len(TRAIN), targets=len(TARGETS)), parts={})
for name, X in (("test (Winter 2025 + Summer 2025)", R[R.test]), ("train", R[~R.test])):
    o = dict(questions=len(X), trials=X.nct.nunique(), drug=round(100 * X.drug.map(bool).mean(), 1), train_drug=round(100 * X.train_drug.map(bool).mean(), 1), pair=round(100 * X.pair.map(bool).mean(), 1),
             n_drug=int(X.drug.map(bool).sum()), n_pair=int(X.pair.map(bool).sum()), trials_pair=int(X[X.pair.map(bool)].nct.nunique()),
             top_drugs=collections.Counter(e for v in X.drug for e in v).most_common(10), top_pairs=collections.Counter(f"{a}>{b}" for v in X.pair for a, b in v).most_common(10),
             by_cat={c: dict(n=len(Y), pair=int(Y.pair.map(bool).sum())) for c, Y in X.groupby("cat")}, pair_roles=X[X.pair.map(bool)].role.value_counts().to_dict())
    OUT["parts"][name] = o; print(name, json.dumps(o)[:1400], "\n")
ex = R[R.test & R.pair.map(bool)].drop_duplicates("nct").head(8)
OUT["examples"] = ex[["nct", "title", "exp", "cmp", "measure", "status", "pair"]].to_dict("records")
for e in OUT["examples"]: print(f"  {e['nct']} | {e['title'][:90]} | {e['exp'][:50]} vs {e['cmp'][:40]} | outcome: {e['measure'][:80]} | {e['status']} | {e['pair']}")
json.dump(OUT, open(H + "out/b_trial_bench_overlap.json", "w"), default=str)
