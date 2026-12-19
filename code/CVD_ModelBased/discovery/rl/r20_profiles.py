#!/usr/bin/env python3
"""RL trial v3 (sequential), step 1 — effect profiles. No data access: reads the grid (region-D estimates) and the judge's per-region caches (H1, H2).

For every entity and target it keeps the estimate and its standard error in the three regions, and turns each estimate into a SPECIFICITY score
    u = (estimate - typical estimate for that target) / spread of that target across entities,
where 'typical' and 'spread' are the median and the robust SD of the region-D estimates over the TRAINING entities. u says how far this entity is from what entities usually show on that target, on one scale for all targets.
Usage: python rl/r20_profiles.py  ->  out/rl/profiles.json"""
import sys, os, json, math, hashlib, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import dv_spec as S
OUT = ROOT + "/out/rl/"; JDIR = ROOT + "/out/judge/"; G = json.load(open(OUT + "grid.json")); T2 = json.load(open(OUT + "table2.json"))
def held(fold, e):
    f = JDIR + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
    if not os.path.exists(f): return None
    x = json.load(open(f))["x"]; return x if x else None
rows = collections.defaultdict(dict)
for pid, cs in G.items():
    for c in cs:
        h1, h2 = held("H1", c["claim"]["E"]), held("H2", c["claim"]["E"])
        rows[pid][(c["fam"], c["target"])] = dict(D=[c["d"], c["se"]], H1=h1, H2=h2)
split = {p: T2[p]["split"] for p in T2}; vals = collections.defaultdict(list)
for pid, d in rows.items():
    if split[pid] == "train":
        for k, x in d.items(): vals[k].append(x["D"][0])
norm = {}
for k, v in vals.items():
    if len(v) >= 8:
        v = np.array(v); med = float(np.median(v)); sd = float(1.4826 * np.median(np.abs(v - med))); fam_floor = 0.05 if S.EST[{"G2B": "gen_bio", "G2D": "gen_out", "C2D": "rate", "C2B": "mean", "B2C": "hr", "G2C": "gen_out", "R2B": "drug_bio"}[k[0]]]["scale"] == "logratio" else 0.02
        norm[k] = (med, max(sd, fam_floor), len(v))
P = {}
for pid, d in rows.items():
    cs = []
    for (fam, tgt), x in d.items():
        if (fam, tgt) not in norm: continue
        med, sd, n = norm[(fam, tgt)]; c = dict(fam=fam, target=tgt)
        for r in ("D", "H1", "H2"):
            if x[r]: c["u" + r] = round((x[r][0] - med) / sd, 4); c["s" + r] = round(x[r][1] / sd, 4)
        cs.append(c)
    P[pid] = dict(kind=T2[pid]["kind"], entity=T2[pid]["entity"], cluster=T2[pid]["cluster"], split=split[pid], cands=cs)
json.dump(P, open(OUT + "profiles.json", "w")); json.dump({"|".join(k): v for k, v in norm.items()}, open(OUT + "profiles_norm.json", "w"))
print("entities", len(P), "| candidates with a specificity score", sum(len(x["cands"]) for x in P.values()), "| targets normalised", len(norm), dict(collections.Counter(k[0] for k in norm)))
