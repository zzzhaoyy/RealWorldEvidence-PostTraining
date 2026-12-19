#!/usr/bin/env python3
"""RL questions with an EXPLICIT reward payload, and the entity-permuted control built from them (audit 2026-12-12, items T1 / T3 / R01).

What was wrong.
  T3  num_all2.json decided the reward rule by whether a row happened to carry the key 'se': 879 precise cells had it (the old RL half), 879 precise cells did not
      (the old SFT half), 1,347 imprecise cells had it. Two cells of the same precision were rewarded by two rules.
  T1  g22_perm_num.py permuted (gold, se) but wrote 'se' only when the source had one, so a target row kept its OLD 'se' when the source had none
      (569 / 541 / 558 rows in seeds 0 / 1 / 2). The control changed the reward tolerance as well as the entity link.

The rule now (one rule for every cell): reward_se = the standard error of the cell's pooled held-out estimate, for ALL rows. An answer within one standard error of the
estimate costs nothing, whatever the precision of the cell. Rows of the old SFT half take their standard error from cells.json.
  num_all3.json              the 3,105 rows of num_all2.json, each with 'reward_se' (no row without it; the old optional key 'se' is removed)
  num_all3_entperm_s<S>.json inside every (family, target) group the whole payload (gold, reward_se, the answer text) is permuted among the entities, with the
                             same random stream as g22_perm_num.py, so the gold assignment equals that of the old control and only the reward payload is repaired.
Asserts: every row has reward_se > 0; per group the multiset of (gold, reward_se) is identical before and after; the question text is unchanged.
Usage: python g23_reward_payload.py  ->  graded/num_all3.json, graded/num_all3_entperm_s{0,1,2}.json, graded/num_all3_build.json"""
import json, os, random, collections, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
rows = json.load(open(HERE + "num_all2.json")); se_of = {c["cid"]: c["se"] for c in json.load(open(HERE + "cells.json"))}
out = []; src = collections.Counter()
for r in rows:
    r = dict(r)
    if r.get("se") is not None: s = r["se"]; src["row"] += 1
    else: s = se_of[r["id"][4:]]; src["cells.json"] += 1
    r.pop("se", None); r["reward_se"] = round(float(s), 4); assert r["reward_se"] > 0, r["id"]; out.append(r)
assert len(out) == 3105 and all("reward_se" in r and "se" not in r for r in out)
def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def write(name, obj):
    p = HERE + name
    with open(p, "x") as f: json.dump(obj, f)
    return sha(p)
info = dict(rows=len(out), reward_se_source=dict(src), sha256={})
info["sha256"]["num_all3.json"] = write("num_all3.json", out)
for seed in (0, 1, 2):
    rng = random.Random(1000 + seed); grp = collections.defaultdict(list)
    for i, r in enumerate(out): grp[(r["fam"], r["target"])].append(i)
    perm = [dict(r, messages=[dict(m) for m in r["messages"]]) for r in out]; changed = 0
    for key in sorted(grp):
        idx = grp[key]; vals = [(out[i]["gold"], out[i]["reward_se"], out[i]["messages"][-1]["content"]) for i in idx]; rng.shuffle(vals)
        for i, (g, s, txt) in zip(idx, vals):
            changed += g != out[i]["gold"]; perm[i]["gold"] = g; perm[i]["reward_se"] = s; perm[i]["messages"][-1]["content"] = txt; perm[i]["label_control"] = "entperm_within_family_target"
        assert sorted((out[i]["gold"], out[i]["reward_se"]) for i in idx) == sorted((perm[i]["gold"], perm[i]["reward_se"]) for i in idx), key
    assert all(a["messages"][:2] == b["messages"][:2] and a["id"] == b["id"] for a, b in zip(out, perm))
    old = json.load(open(HERE + f"num_all2_entperm_s{seed}.json")); same_gold = sum(a["gold"] == b["gold"] for a, b in zip(old, perm))
    info[f"perm_s{seed}"] = dict(groups=len(grp), estimates_changed=changed, gold_equal_to_old_control=same_gold, rows_whose_tolerance_differs_from_old_control=sum((a.get("se") or 0.0) != b["reward_se"] for a, b in zip(old, perm)))
    info["sha256"][f"num_all3_entperm_s{seed}.json"] = write(f"num_all3_entperm_s{seed}.json", perm)
json.dump(info, open(HERE + "num_all3_build.json", "w"), indent=1); print(json.dumps(info, indent=1))
