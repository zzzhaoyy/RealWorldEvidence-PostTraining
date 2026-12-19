#!/usr/bin/env python3
"""Does evidence about one disease extrapolate to SIMILAR diseases? (2026-12-14, development analysis; development runs on test entities only)
Question 2026-12-14: does training on a disease / mechanism carry over to questions about similar diseases or mechanisms, e.g. through comorbidity?
Same panel as g40_exposure.py: every test question (its entity was never trained on) x 100 (run, round) models whose training sets differ by chance.
A training answer can speak to a test question when it has the same type and the same unit (row: target pair | sgn: target | con: modifier | col: target).
It AGREES when it names the same winner as the test question's cohort answer, DISAGREES when it names the other one.
Entity similarity, three rule-defined versions (aggregates of the cohort's released effect table only):
    comorbid  conditions only: log rate ratio of a new diagnosis of Y in people with X, or of X in people with Y (the larger of the two that exist)
    profile   correlation of the two entities' effects over shared (family, target) cells, each cell standardised over TRAINING entities of the same kind
    placebo   a fixed pseudo-random order of the training entities (hash); must show nothing
Neighbours NB(Y) = the K most similar TRAINING entities of the same kind.
Features (log2(1 + count), counted in the run's training set):
    row / sgn / con   A_nb, A_far = agreeing same-unit answers about a neighbour / a non-neighbour;  D_nb, D_far = disagreeing ones;  E_nb = other answers of the type about a neighbour
    col (Y1, Y2; t)   A_nb, D_nb = same-target answers in which a neighbour of Y1 or Y2 wins or loses in the way that supports / contradicts the test answer;
                      T_far = same-target answers without any neighbour;  E_nb = answers of the type on other targets that involve a neighbour
Model: forced-choice correct ~ features, question fixed effects and (run, round, type) fixed effects, per operator. If knowledge follows disease similarity,
agreeing evidence helps more and disagreeing evidence hurts more when it is about a neighbour: A_nb - A_far > 0, D_nb - D_far < 0, and not so for the placebo.
Intervals: test entity clusters resampled (500 draws). Aggregates only. Usage: python g41_entity_exposure.py -> out/g_entity_exposure.json"""
import json, os, glob, collections, hashlib, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; T = json.load(open(H + "suite_gtest.json")); T2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json"))
FAM = {"C2D", "C2B", "B2C", "R2B", "G2B", "G2D", "G2C"}; KS = (5, 10); SIMS = ("comorbid", "profile", "placebo")
def hsh(s): return int(hashlib.blake2b(s.encode(), digest_size=6).hexdigest(), 16)
name = {p: v["entity"] for p, v in T2.items()}; kind = {p: v["kind"] for p, v in T2.items()}; TRAIN = [p for p, v in T2.items() if v["split"] == "train"]
cell = {p: {(c["fam"], c["target"]): c["d"] for c in v["cands"]} for p, v in T2.items()}
mu = {}
for k in ("cond", "drug", "gene"):
    acc = collections.defaultdict(list)
    for p in TRAIN:
        if kind[p] == k:
            for c, d in cell[p].items(): acc[c].append(d)
    mu[k] = {c: (float(np.mean(v)), float(np.std(v)) or 1.0) for c, v in acc.items() if len(v) >= 5}
def zprof(p): m = mu[kind[p]]; return {c: (d - m[c][0]) / m[c][1] for c, d in cell[p].items() if c in m}
ZP = {p: zprof(p) for p in T2}
def sim(kindof, x, y):
    if kindof == "comorbid":
        if kind[y] != "cond": return None
        v = [cell[x].get(("C2D", name[y])), cell[y].get(("C2D", name[x]))]; v = [z for z in v if z is not None]; return max(v) if v else None
    if kindof == "profile":
        k = [c for c in ZP[x] if c in ZP[y]]
        if len(k) < 8: return None
        return float(np.corrcoef([ZP[x][c] for c in k], [ZP[y][c] for c in k])[0, 1])
    return hsh(f"placebo|{x}|{y}") / 2 ** 48
def neighbours(kindof, y, K):
    c = [(sim(kindof, x, y), x) for x in TRAIN if kind[x] == kind[y]]; c = sorted([z for z in c if z[0] is not None and z[0] == z[0]], reverse=True)
    return frozenset(x for _, x in c[:K]) if len(c) >= 2 * K else None
def parse(id_, typ, gold):
    tk = id_.split("|"); i = [k for k, t in enumerate(tk) if t in FAM][-1]; op = typ.split("|")[0]; rest = tk[i + 1:]
    if op == "row": return dict(op=op, ents=(tk[i - 1],), unit=tuple(sorted(rest)), win=(rest[gold] if gold in (0, 1) else None))
    if op == "col": return dict(op=op, ents=(rest[1], rest[2]), unit=(rest[0],), win=(rest[1 + gold] if gold in (0, 1) else None))
    if op == "con": return dict(op=op, ents=(tk[i - 1],), unit=(rest[1],), win=(gold if gold in (0, 1) else None))
    return dict(op=op, ents=(tk[i - 1],), unit=(rest[0],), win=gold)                                         # sgn: the band itself
Q = [dict(parse(x["id"], x["meta"]["type"], x["gold"]), id=x["id"], type=x["meta"]["type"], gold=x["gold"], cl=x["meta"].get("cluster") or x["meta"].get("pid")) for x in T]
assert all(e in T2 and T2[e]["split"] == "test" for q in Q for e in q["ents"]), "test question with an unknown or non-test entity"
ID = {q["id"]: i for i, q in enumerate(Q)}; N = len(Q); gold = np.array([q["gold"] for q in Q]); dirm = gold != 2
NB = {(s, K): {e: neighbours(s, e, K) for e in {e for q in Q for e in q["ents"]}} for s in SIMS for K in KS}
FE = dict(row=("A_nb", "A_far", "D_nb", "D_far", "E_nb"), sgn=("A_nb", "A_far", "D_nb", "D_far", "E_nb"), con=("A_nb", "A_far", "D_nb", "D_far", "E_nb"), col=("A_nb", "D_nb", "T_far", "E_nb"))
RUNS = sorted(os.path.basename(f)[:-9] for f in glob.glob(H + "out/g_*_sel.json") if "PERM" not in f); Y = []; X = {k: {f: [] for f in set(sum(FE.values(), ()))} for k in NB}
for tag in RUNS:
    for r in (1, 2, 3, 4):
        ft, fr = H + f"out/{tag}_r{r}_test.json", H + f"train/{tag}_r{r}.json"
        if not (os.path.exists(ft) and os.path.exists(fr)): continue
        d = json.load(open(ft)); y = np.full(N, np.nan)
        for id_, s0 in zip(d["ids"], d["s0"]):
            i = ID[id_]; v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); y[i] = float(int(v[:2].argmax()) == gold[i])
        if np.isnan(y[dirm]).any(): continue
        U = collections.defaultdict(list); TE = collections.defaultdict(list)
        for row in json.load(open(fr)):
            p = parse(row["id"], row["type"], int(row["gold"])); U[(row["type"], p["unit"])].append(p); TE[row["type"]].append(p)
        f = {k: {n: np.zeros(N) for n in X[k]} for k in NB}
        for i, q in enumerate(Q):
            if not dirm[i]: continue
            same = U.get((q["type"], q["unit"]), ()); other = [p for p in TE.get(q["type"], ()) if p["unit"] != q["unit"]]
            for k in NB:
                nb = [NB[k][e] for e in q["ents"]]
                if any(n is None for n in nb): continue
                if q["op"] == "col":
                    n1, n2 = nb; w = q["ents"].index(q["win"])                                               # 0: Y1 wins in the cohort
                    for p in same:
                        if p["win"] is None:
                            if not (set(p["ents"]) & (n1 | n2)): f[k]["T_far"][i] += 1
                            continue
                        lose = [e for e in p["ents"] if e != p["win"]][0]; s1 = (p["win"] in n1) + (lose in n2); s2 = (p["win"] in n2) + (lose in n1)   # support for Y1 / for Y2
                        if s1 + s2 == 0: f[k]["T_far"][i] += 1
                        f[k]["A_nb"][i] += s1 if w == 0 else s2; f[k]["D_nb"][i] += s2 if w == 0 else s1
                    f[k]["E_nb"][i] = sum(bool(set(p["ents"]) & (n1 | n2)) for p in other)
                else:
                    n1 = nb[0]
                    for p in same:
                        near = p["ents"][0] in n1
                        if p["win"] is None: continue
                        f[k][("A_" if p["win"] == q["win"] else "D_") + ("nb" if near else "far")][i] += 1
                    f[k]["E_nb"][i] = sum(p["ents"][0] in n1 for p in other)
        Y.append(y)
        for k in NB:
            for n in X[k]: X[k][n].append(f[k][n])
Y = np.stack(Y, 1); C = Y.shape[1]; print(f"{len(RUNS)} runs, {C} conditions")
types = sorted({q["type"] for q in Q}); tyi = np.array([types.index(q["type"]) for q in Q]); cls = sorted({q["cl"] for q in Q}); cli = np.array([cls.index(q["cl"]) for q in Q]); ncl = len(cls)
def within(M, idx):
    out = np.zeros_like(M)
    for t in set(tyi[idx]):
        m = np.where(tyi[idx] == t)[0]; A = M[m]; out[m] = A - A.mean(1, keepdims=True) - A.mean(0, keepdims=True) + A.mean()
    return out
rng = np.random.default_rng(0); R = dict(conditions=C, runs=RUNS, note="development runs, test entities; log2(1 + count) features; question and (run, round, type) fixed effects", fits={})
for (s, K) in NB:
    for op, ks in FE.items():
        ok = np.array([q["op"] == op and all(NB[(s, K)][e] is not None for e in q["ents"]) for q in Q]); idx = np.where(dirm & ok)[0]
        if len(idx) < 50: continue
        yw = within(100 * Y[idx], idx); raw = [np.stack(X[(s, K)][k], 1)[idx] for k in ks]; Xw = [within(np.log2(1 + a), idx) for a in raw]
        G = np.array([[np.einsum("qc,qc->q", a, b) for b in Xw] for a in Xw]); g = np.array([np.einsum("qc,qc->q", a, yw) for a in Xw]); beta = np.linalg.lstsq(G.sum(2), g.sum(1), rcond=None)[0]
        cq = cli[idx]; Gc = np.array([[np.bincount(cq, G[a, b], ncl) for b in range(len(ks))] for a in range(len(ks))]); gc = np.array([np.bincount(cq, g[a], ncl) for a in range(len(ks))]); boot = []
        for _ in range(500):
            w = np.bincount(rng.integers(0, ncl, ncl), minlength=ncl).astype(float); boot.append(np.linalg.lstsq((Gc * w).sum(2), (gc * w).sum(1), rcond=None)[0])
        boot = np.array(boot); ci = lambda v: [round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)]
        res = {k: dict(beta=round(float(beta[j]), 2), ci=ci(boot[:, j]), share_cells=round(float((raw[j] >= 1).mean()), 4), mean_count=round(float(raw[j].mean()), 3)) for j, k in enumerate(ks)}
        if "A_far" in ks:
            a, b, c, d = (ks.index(z) for z in ("A_nb", "A_far", "D_nb", "D_far"))
            res["A_nb - A_far"] = dict(beta=round(float(beta[a] - beta[b]), 2), ci=ci(boot[:, a] - boot[:, b])); res["D_nb - D_far"] = dict(beta=round(float(beta[c] - beta[d]), 2), ci=ci(boot[:, c] - boot[:, d]))
        else:
            a, c = ks.index("A_nb"), ks.index("D_nb"); res["A_nb - D_nb"] = dict(beta=round(float(beta[a] - beta[c]), 2), ci=ci(boot[:, a] - boot[:, c]))
        R["fits"][f"{s}|K{K}|{op}"] = dict(questions=int(len(idx)), **res)
        print(f"\n{s:8s} K={K:2d} {op}: {len(idx)} questions")
        for k, v in res.items(): print(f"    {k:13s} {v['beta']:+7.2f} {v['ci']}" + (f"   cells with >=1: {100 * v['share_cells']:.1f}%  mean count {v['mean_count']:.2f}" if "share_cells" in v else ""))
ex = {e[2:]: sorted(x[2:] for x in NB[(s, 5)][e]) for s in ("comorbid", "profile") for e in ("C_angina", "C_type2_diabetes") if e in NB[(s, 5)] and NB[(s, 5)][e]}; R["example_neighbours"] = {s: {e[2:]: sorted(x[2:] for x in NB[(s, 5)][e]) for e in ("C_angina", "C_type2_diabetes") if NB[(s, 5)].get(e)} for s in ("comorbid", "profile")}
json.dump(R, open(H + "out/g_entity_exposure.json", "w"), indent=1); print("\nneighbours (K=5):", json.dumps(R["example_neighbours"])[:900])
