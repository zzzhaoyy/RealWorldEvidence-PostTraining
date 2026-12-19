#!/usr/bin/env python3
"""RL trial v2, step 2 — the offline table of the rebuilt task (reads the grid and the judge's per-region caches; imports no data tool).

Per candidate (one entity, one target, one family; all candidates of a family have the same form):
  label1 / label2   verdict in held-out region H1 alone / in H2 alone (same rule as before, applied to one region)
  p1 / p2           plug-in probabilities from region D for a check in a region of H1's / H2's size
  prior             what is typical for this TARGET in this family: verdict frequencies over the TRAINING entities in H1 (leave-one-out for a training entity), shrunk towards the family's frequencies
  r1 / r2           Brier(prior, label) - Brier(p, label) if decided else 0;   s1 / s2 = P(decided) * |p - prior|^2  (the analyst's region-D score)
Training and validation use H1 (r1, s1); the test uses H2 (r2, s2): the policy never trains on a label from the test population.
Split for this trial: train = original train + the extra test problems not linked to a core test cluster; val = val; test = core test (+ linked extras).
Usage: python rl/r11_table2.py  ->  out/rl/table2.json"""
import sys, os, json, math, hashlib, collections
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import dv_spec as S
OUT = ROOT + "/out/rl/"; JDIR = ROOT + "/out/judge/"; N = {"D": 169508, "H1": 138257, "H2": 194402}; KAP = {f: math.sqrt(N["D"] / N[f]) for f in ("H1", "H2")}; SHRINK = 3.0
G = json.load(open(OUT + "grid.json")); META = json.load(open(OUT + "grid_meta.json"))
core_test = {m["cluster"] for m in META.values() if m["split"] == "test"}
def split_of(m): return "train" if m["split"] == "train" or (m["split"] == "test2" and m["cluster"] not in core_test) else "val" if m["split"] == "val" else "test"
SPLIT = {p: split_of(m) for p, m in META.items()}
def held(fold, e):
    f = JDIR + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
    if not os.path.exists(f): return None
    x = json.load(open(f))["x"]; return tuple(x) if x else None
def pdec(d, se, scale, kap):
    m = S.MARGIN[scale]; sh = kap * se; tau = math.hypot(se, sh); thr = max(m, S.ZMIN * sh); c0 = m - 1.96 * sh
    return (1 - S.ncdf((thr - d) / tau)) + S.ncdf((-thr - d) / tau) + ((S.ncdf((c0 - d) / tau) - S.ncdf((-c0 - d) / tau)) if c0 > 0 else 0)
def brier(p, v): return sum((p[k] - (k == v)) ** 2 for k in range(3))
rows = {}; lab = collections.Counter()
for pid, cs in G.items():
    out = []
    for c in cs:
        sc = S.scale_of(c["claim"]); x = dict(fam=c["fam"], target=c["target"], d=c["d"], se=c["se"])
        for i, fold in ((1, "H1"), (2, "H2")):
            h = held(fold, c["claim"]["E"]); x[f"label{i}"] = S.verdict(c["claim"], {fold: [h]})[0] if h else "na"; x[f"p{i}"] = S.plug_in(c["d"], c["se"], sc, KAP[fold]); x[f"dec{i}"] = pdec(c["d"], c["se"], sc, KAP[fold]); lab[(fold, str(x[f"label{i}"]))] += 1
        out.append(x)
    rows[pid] = out
# priors from the training entities (labels of H1)
fam_cnt = collections.defaultdict(lambda: [1.0, 1.0, 1.0]); tgt_cnt = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
for pid, cs in rows.items():
    if SPLIT[pid] != "train": continue
    for x in cs:
        if x["label1"] in (0, 1, 2): fam_cnt[x["fam"]][x["label1"]] += 1; tgt_cnt[(x["fam"], x["target"])][x["label1"]] += 1
FAM = {f: [v / sum(n) for v in n] for f, n in fam_cnt.items()}
def prior(fam, target, own=None):
    n = list(tgt_cnt.get((fam, target), [0.0, 0.0, 0.0]))
    if own in (0, 1, 2): n[own] -= 1
    b = FAM.get(fam, [1 / 3] * 3); t = sum(n); return [(n[k] + SHRINK * b[k]) / (t + SHRINK) for k in range(3)]
T = {}
for pid, cs in rows.items():
    for x in cs:
        pr = prior(x["fam"], x["target"], x["label1"] if SPLIT[pid] == "train" else None); x["prior"] = [round(v, 4) for v in pr]
        for i in (1, 2):
            v, p = x[f"label{i}"], x[f"p{i}"]; x[f"r{i}"] = round(brier(pr, v) - brier(p, v), 4) if v in (0, 1, 2) else 0.0; x[f"s{i}"] = round(x[f"dec{i}"] * sum((a - b) ** 2 for a, b in zip(p, pr)), 4)
            x[f"p{i}"] = [round(a, 4) for a in p]; del x[f"dec{i}"]
    T[pid] = dict(kind=META[pid]["kind"], entity=META[pid]["entity"], cluster=META[pid]["cluster"], split=SPLIT[pid], cands=cs)
json.dump(T, open(OUT + "table2.json", "w")); json.dump({f: [round(v, 3) for v in p] for f, p in FAM.items()}, open(OUT + "table2_family_prior.json", "w"))
print("entities by split:", dict(collections.Counter(SPLIT.values())), "| kinds:", {s: dict(collections.Counter(META[p]["kind"] for p in SPLIT if SPLIT[p] == s)) for s in ("train", "val", "test")})
print("verdict labels:", {f: {k[1]: n for k, n in lab.items() if k[0] == f} for f in ("H1", "H2")})
print("family priors (up, down, none):", {f: [round(v, 2) for v in p] for f, p in sorted(FAM.items())})
for s, i in (("train", 1), ("val", 1), ("test", 2)):
    by = collections.defaultdict(list)
    for pid, x in T.items():
        if x["split"] == s:
            for c in x["cands"]: by[c["fam"]].append(c[f"r{i}"])
    print(f"{s}: mean reward of one candidate by family:", {f: (round(sum(v) / len(v), 3), len(v)) for f, v in sorted(by.items())})
