#!/usr/bin/env python3
"""Label controls for the effect-modification arm F_WXS (2026-12-08, review memo 2.4: does cohort supervision overturn a systematic prior, and what replaces it?).
F_WXS = 1,800 UK Biobank training-entity questions: 600 one-entity comparisons, 600 two-entity comparisons, 600 effect-modification questions ('in which group of
people is this effect stronger'). All three untrained open backbones answer the effect-modification TEST questions far below chance (they pick the higher-risk
group); F_WXS training moves the 7B model to about 78 on entities it never saw. Two controls change only the answers of the 600 effect-modification rows:
  F_WXS_emSHF  shuffled inside the family (the paper's 'shuffled' control): the link between question and answer is destroyed, the answer counts of the family stay.
  F_WXS_emEP   permuted across entities inside groups that share family, target and the two groups of people (the paper's entity-permuted control): which ENTITY goes
               with which answer is destroyed; anything a learner can know without the entity (e.g. 'the effect is weaker in the older group') is kept.
Outputs: train/F_WXS_emSHF.json, train/F_WXS_emEP.json, out/em_controls_build.json. Question text and verified answers only. Usage: python t51_build_em_controls.py"""
import json, os, random, collections
H = os.path.dirname(os.path.abspath(__file__)) + "/"; R = json.load(open(H + "train/F_WXS.json")); info = {}
def opts(r): L = r["messages"][1]["content"].split("\n\nOptions:\n", 1)[1].split("\n\n")[0].split("\n"); return (L[0][3:], L[1][3:])
def build(name, key, seed):
    rows = [dict(r, messages=[dict(m) for m in r["messages"]]) for r in R]; G = collections.defaultdict(list)
    for i, r in enumerate(rows):
        if r["form"] == "sub": G[key(r)].append(i)
    rng = random.Random(seed); same = n = single = 0
    for k in sorted(G):
        ix = G[k]; g = [rows[i]["gold"] for i in ix]; p = g[:]; rng.shuffle(p); single += len(ix) == 1
        for i, v in zip(ix, p):
            same += v == rows[i]["gold"]; n += 1; rows[i]["gold"] = v; rows[i]["messages"][-1]["content"] = "ABC"[v]; rows[i]["label_source"] = name
    json.dump(rows, open(H + f"train/{name}.json", "w")); info[name] = dict(rows=len(rows), em_rows=n, groups=len(G), em_rows_in_groups_of_one=single, em_same_as_truth_pct=round(100 * same / n, 1))
build("F_WXS_emSHF", lambda r: r["family"], 20261208)
build("F_WXS_emEP", lambda r: (r["family"], r["qid"].split("|")[2], opts(r)), 20261208)
json.dump(info, open(H + "out/em_controls_build.json", "w"), indent=1); print(json.dumps(info, indent=1))
