#!/usr/bin/env python3
"""Why does training help on disease-course questions and not on disease-profile or genetics questions?  A description of each question family from the data side. CPU only; reads the effect grid, the judge's caches and saved answers.
 1 how dense the real signal is:   share of (entity, target) effects that are clear at all in the held-out regions; how many entities there are to learn from
 2 what the possible questions look like:   of all pairs of targets, the share with a real difference / no clear difference / undecided (dropped)
 3 the noise ceiling:   how often the queryable region D alone gives the held-out answer
 4 what the untrained model already knows:   forced choice between the two named options, before and after training (position-free answers)
 5 is there anything entity-specific to get right:   reversal pairs (same two entities, two targets, the stronger entity swaps) as a share of all question pairs, and how often both are answered correctly
Usage: python kgx/k60_diagnose.py  ->  screen + out/kgx/diagnose.json"""
import sys, os, json, hashlib, collections, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import kgenv as K, dv_spec as S
T2 = K.T2; G = json.load(open(K.RL + "grid.json")); JDIR = ROOT + "/out/judge/"; FAMS = ["C2D", "C2B", "R2B", "B2C", "G2B", "G2D", "G2C"]
FN = {"C2D": "disease course", "C2B": "disease profile", "R2B": "drug response", "B2C": "risk factor", "G2B": "variant->biomarker", "G2D": "variant->disease", "G2C": "disease<-variant"}; R = {}
def held(fold, e):
    f = JDIR + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
    if not os.path.exists(f): return None
    x = json.load(open(f))["x"]; return tuple(x) if x else None
# ---- 1 and 2: signal density and the make-up of all possible questions
H = {}; dens = collections.defaultdict(lambda: [0, 0]); mk = collections.defaultdict(collections.Counter); ents = collections.defaultdict(lambda: collections.defaultdict(set)); gap = collections.defaultdict(list)
for pid in sorted(G):
    by = collections.defaultdict(list)
    for c in G[pid]:
        e = c["claim"]["E"]; h1, h2 = held("H1", e), held("H2", e)
        if not (h1 and h2): continue
        H[(pid, c["fam"], c["target"])] = (h1, h2); d, s = S.ivw([h1, h2]); m = S.MARGIN[S.EST[e["type"]]["scale"]]; dens[c["fam"]][1] += 1; dens[c["fam"]][0] += (abs(d) >= m and abs(d) / s >= S.ZCLEAR and S.sgn(h1[0]) == S.sgn(h2[0])); by[c["fam"]].append((c, h1, h2))
        ents[c["fam"]][T2[pid]["split"]].add(pid)
    for fam, cs in by.items():
        for (a, a1, a2), (b, b1, b2) in itertools.combinations(cs, 2):
            v, d, s = S.verdict(dict(form="contrast", A=a["claim"]["E"], B=b["claim"]["E"]), {"H1": [a1, b1], "H2": [a2, b2]}); mk[fam]["real" if v in (0, 1) else "none" if v == 2 else str(v)] += 1
            if v in (0, 1): gap[fam].append(abs(d))
print("1-2. THE DATA BEHIND EACH FAMILY (held-out regions)")
print(f"   {'family':20s} {'entities train/test':>20s} {'effects':>8s} {'clear effects':>14s} | all pairs of targets for one entity: {'real difference':>16s} {'no difference':>14s} {'undecided':>10s} {'nothing clear':>14s} | of the decided ones 'no difference'")
for f in FAMS:
    n = sum(mk[f].values()); dec = mk[f]["real"] + mk[f]["none"]; R[f] = dict(train_entities=len(ents[f]["train"]), test_entities=len(ents[f]["test"]), effects=dens[f][1], clear=dens[f][0], pairs=n, **{k: mk[f][k] for k in ("real", "none", "amb", "weak")})
    print(f"   {FN[f]:20s} {len(ents[f]['train']):>9d} / {len(ents[f]['test']):<8d} {dens[f][1]:8d} {dens[f][0]:6d} ({100 * dens[f][0] / dens[f][1]:4.1f}%) | {'':36s} {100 * mk[f]['real'] / n:15.1f}% {100 * mk[f]['none'] / n:13.1f}% {100 * mk[f]['amb'] / n:9.1f}% {100 * mk[f]['weak'] / n:13.1f}% | {100 * mk[f]['none'] / max(1, dec):5.1f}%")
# ---- 3 to 5 on the test questions
D = {(pid, c["fam"], c["target"]): (c["d"], c["se"], c["claim"]["E"]) for pid in G for c in G[pid]}
def free(name, form): return np.array(json.load(open(K.OUT + f"order_{name}__{form}__test.json"))["pred_free"])
def forced(name, form):
    o = json.load(open(K.OUT + f"order_{name}__{form}__test.json")); s0 = np.array(o["s_orig"]); s1 = np.array(o["s_swap"]); return ((s0[:, 1] + s1[:, 0]) > (s0[:, 0] + s1[:, 1])).astype(int)
for form in ("within", "cross"):
    qs = K.questions(form, "test"); g = np.array([q["gold"] for q in qs]); fam = np.array([q["fam"] for q in qs]); u, t = free("base", form), free("sft_none", form); fu, ft = forced("base", form), forced("sft_none", form); b = np.array(json.load(open(K.OUT + f"pred_mf_blind__mf__{form}__test.json"))["pred"])
    sides = lambda q: ((q["pid"], q["a"]), (q["pid"], q["b"])) if form == "within" else ((q["pid"], q["target"]), (q["pid_b"], q["target"])); orc = np.full(len(qs), -1)
    for i, q in enumerate(qs):
        (pa, ta), (pb, tb) = sides(q); A, B = D.get((pa, q["fam"], ta)), D.get((pb, q["fam"], tb))
        if A and B: orc[i] = S.oracle_D(dict(form="contrast", A=A[2], B=B[2]), [A[:2], B[:2]])[0]
    print(f"\n3-5. TEST QUESTIONS [{'one entity, two targets' if form == 'within' else 'one target, two entities'}]")
    print(f"   {'family':20s} {'n':>5s} {'truth none':>10s} | {'region D alone':>14s} | {'target stats':>12s} | all: untrained -> trained | real differences, forced choice: untrained -> trained | reversal pairs: n (share of same-group pairs), both right untrained -> trained")
    key = (lambda q: frozenset((q["pid"], q["pid_b"]))) if form == "cross" else (lambda q: frozenset((q["a"], q["b"]))); who = (lambda i, p: (qs[i]["pid"], qs[i]["pid_b"], None)[p[i]]) if form == "cross" else (lambda i, p: (qs[i]["a"], qs[i]["b"], None)[p[i]])
    for f in FAMS:
        m = fam == f; d = m & (g != 2); grp = collections.defaultdict(list)
        if not m.sum(): continue
        for i in np.where(d)[0]: grp[key(qs[i])].append(i)
        allp = [(i, j) for ix in grp.values() for i, j in itertools.combinations(ix, 2) if form == "cross" or qs[i]["pid"] != qs[j]["pid"]]; rev = [(i, j) for i, j in allp if who(i, g) != who(j, g)]
        br = lambda p: 100 * np.mean([who(i, p) == who(i, g) and who(j, p) == who(j, g) for i, j in rev]) if rev else float("nan")
        R[f"{form}|{f}"] = dict(n=int(m.sum()), none=100 * (g[m] == 2).mean(), oracleD=100 * (orc[m] == g[m]).mean(), blind=100 * (b[m] == g[m]).mean(), untrained=100 * (u[m] == g[m]).mean(), trained=100 * (t[m] == g[m]).mean(), forced_u=100 * (fu[d] == g[d]).mean() if d.sum() else None, forced_t=100 * (ft[d] == g[d]).mean() if d.sum() else None, pairs=len(allp), reversal=len(rev), both_u=br(u), both_t=br(t))
        print(f"   {FN[f]:20s} {m.sum():5d} {100 * (g[m] == 2).mean():9.1f}% | {100 * (orc[m] == g[m]).mean():13.1f}% | {100 * (b[m] == g[m]).mean():11.1f}% | {100 * (u[m] == g[m]).mean():5.1f} -> {100 * (t[m] == g[m]).mean():5.1f} | {100 * (fu[d] == g[d]).mean() if d.sum() else float('nan'):5.1f} -> {100 * (ft[d] == g[d]).mean() if d.sum() else float('nan'):5.1f} (n={d.sum()}) | {len(rev)} of {len(allp)} ({100 * len(rev) / max(1, len(allp)):.0f}%), {br(u):.1f} -> {br(t):.1f}")
json.dump(R, open(K.OUT + "diagnose.json", "w"), indent=1, default=float)
