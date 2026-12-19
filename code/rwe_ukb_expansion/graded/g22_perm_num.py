#!/usr/bin/env python3
"""Label control for graded-reward RL (2026-12-08): the RL questions of num_all2.json with their held-out estimates permuted across entities.
Inside every group of questions that share the family and the target (the template of a number question with the entity slot blanked), the (gold, se) pairs
are permuted among the entities. Everything an entity-blind learner can use (the distribution of estimates per family and target) is kept; the link between an
entity and its estimate is destroyed. The question text is unchanged. RL on this file from the same start and with the same settings as rl_top_s* is the
entity-permuted control of the RL gain (as the entity-permuted supervised runs are for SFT).
Usage: python g22_perm_num.py --seed S  ->  graded/num_all2_entperm_s<S>.json"""
import json, os, random, argparse, collections
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--src", default="num_all2.json"); a = ap.parse_args()
rows = json.load(open(HERE + a.src)); rng = random.Random(1000 + a.seed)
grp = collections.defaultdict(list)
for i, r in enumerate(rows): grp[(r["fam"], r["target"])].append(i)
out = [dict(r) for r in rows]; changed = 0
for key in sorted(grp):
    idx = grp[key]; vals = [(rows[i]["gold"], rows[i].get("se")) for i in idx]; rng.shuffle(vals)
    for i, (g, s) in zip(idx, vals):
        changed += g != rows[i]["gold"]; out[i]["gold"] = g
        if s is not None: out[i]["se"] = s
        out[i]["label_control"] = "entperm_within_family_target"
dst = HERE + f"num_all2_entperm_s{a.seed}.json"
with open(dst, "x") as f: json.dump(out, f)
print(f"{len(rows)} rows, {len(grp)} groups, {changed} estimates changed ({100 * changed / len(rows):.1f}%) -> {dst}")
