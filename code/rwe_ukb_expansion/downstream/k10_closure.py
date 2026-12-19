#!/usr/bin/env python3
"""Evidence closure (2026-12-15): EVERY comparison question that the released effects of the TRAINING entities can answer, with the gold rule, the wording
and the exclusion rules of rl/r50_questions.py (one entity, two targets) and rl/r60_cross_questions.py (one target, two entities). The paper's pool holds at
most 40 pairs per entity and family and 400 pairs per family and target, capped at 9,000; nothing else is new here: no new estimate is read from the cohort,
only the cached aggregate estimates of the two held-out regions from which the pool was already built. Evaluation entities never enter (asserted).
Output: out/k_closure.json = {"q": [[op, fam, fixed, optA, optB, gold, d, se], ...], "open": [same, gold = -1], "margin": {fam: m}, "n_effects": ...}; d, se = pooled
contrast |A| - |B| and its standard error; "open" = pairs with at least one clear effect whose contrast the rule leaves undecided ('amb'); pairs of two unclear effects
('weak') are only counted.
Usage: python k10_closure.py"""
import sys, os, json, hashlib, collections, itertools
D = "/path/to/workspace/CVD_ModelBased/discovery/"; H = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, D); import dv_spec as S
OUT = D + "out/rl/"; G = json.load(open(OUT + "grid.json")); T2 = json.load(open(OUT + "table2.json"))
def held(fold, e):
    f = D + "out/judge/" + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
    if not os.path.exists(f): return None
    x = json.load(open(f))["x"]; return tuple(x) if x else None
def evalname(t): return any(p + t in T2 and T2[p + t]["split"] != "train" for p in ("C_", "G_", "R_"))
row = collections.defaultdict(list); col = collections.defaultdict(list); used = set(); skipped = 0
for pid in sorted(G):
    if T2[pid]["split"] != "train": continue
    for c in G[pid]:
        if evalname(c["target"]): skipped += 1; continue
        h1, h2 = held("H1", c["claim"]["E"]), held("H2", c["claim"]["E"])
        if h1 and h2: r = (pid, c["target"], c["claim"]["E"], h1, h2); row[(pid, c["fam"])].append(r); col[(c["fam"], c["target"])].append(r); used.add((pid, c["fam"], c["target"]))
out = []; open_ = []; margin = {}; drop = collections.Counter(); n = collections.Counter()
def add(op, fam, fixed, a, b, na, nb):
    v, d, se = S.verdict(dict(form="contrast", A=a[2], B=b[2]), {"H1": [a[3], b[3]], "H2": [a[4], b[4]]})
    margin[fam] = float(S.MARGIN[S.scale_of(dict(form="contrast", A=a[2], B=b[2]))])
    if v == "amb": open_.append([op, fam, fixed, na, nb, -1, round(float(d), 4), round(float(se), 5)])
    if v not in (0, 1, 2): drop[v] += 1; return
    out.append([op, fam, fixed, na, nb, int(v), round(float(d), 4), round(float(se), 5)]); n[(op, fam)] += 1
for (pid, fam), L in sorted(row.items()):
    if len(L) >= 4:
        for a, b in itertools.combinations(L, 2): add("row", fam, pid, a, b, a[1], b[1])
for (fam, t), L in sorted(col.items()):
    for a, b in itertools.combinations(L, 2): add("col", fam, t, a, b, a[0], b[0])
assert all(T2[q[2] if q[0] == "row" else q[3]]["split"] == "train" for q in out)
json.dump(dict(q=out, open=open_, margin=margin, n_effects=len(used)), open(H + "out/k_closure.json", "w"))
print("effects used", len(used), "| effects skipped (target is an evaluation entity)", skipped, "| questions", len(out), "| undecided", dict(drop)); print({"|".join(k): v for k, v in sorted(n.items())}); print("gold", collections.Counter(q[5] for q in out))
