#!/usr/bin/env python3
"""What does a released answer teach, below the level of the question type? (2026-12-13, development analysis; test entities of the development runs only)
Request 2026-12-13: test which training data give a gain on which answers, then design a training whose direction can be chosen.
The development runs of g20_loop.py / g23_ppl_loop.py drew different questions inside each type, so the same test question (entities never trained on) was
answered by ~100 models whose training sets happened to contain, or not contain, answers that share something with it. Unit: test question x (run, round).
Shared things, counted in the run's training set:
    row  (one entity, two targets a,b): pair = same type, same target pair | tgt = same type, a or b in another pair | twin = other polarity, same pair
                                        | cross = other operators of the family that involve a or b
    col  (one target, two entities):     tgt = same type, same target | twin = other polarity, same target | cross = other operators, same family + target
    con  (one effect, two groups):       mod = same type, same modifier | modx = other con type, same modifier | tgt = same type, same target
    sgn  (one effect):                   tgt = same type, same target | cross = other operators, same family + target
Model: forced-choice correct ~ sum_k beta_k * 1[count_k >= 1] (+ a second fit on log2(1 + count_k)) with question fixed effects and (run, round, type) fixed
effects, fitted per operator. The panel is complete, so the two-way within transform is exact. A question's own difficulty and a run's overall level cannot
produce a coefficient. beta_k = points of accuracy on a test question when the training set holds at least one such answer.
Intervals: test entity clusters resampled (500 draws). Runs with permuted answers (DEFPERM) are left out. Aggregates only.
Usage: python g40_exposure.py -> out/g_exposure.json"""
import json, os, glob, collections, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; T = json.load(open(H + "suite_gtest.json")); FAM = {"C2D", "C2B", "B2C", "R2B", "G2B", "G2D", "G2C"}
def parse(id_, typ):
    tk = id_.split("|"); i = [k for k, t in enumerate(tk) if t in FAM][-1]; op, pol, fam = typ.split("|"); rest = tk[i + 1:]
    if op == "row": return dict(op=op, pol=pol, fam=fam, tg=tuple(sorted(rest)), mod=None)
    if op == "col": return dict(op=op, pol=pol, fam=fam, tg=(rest[0],), mod=None)
    if op == "con": return dict(op=op, pol=pol, fam=fam, tg=(rest[0],), mod=rest[1])
    return dict(op=op, pol=pol, fam=fam, tg=(rest[0],), mod=None)
Q = [dict(parse(x["id"], x["meta"]["type"]), id=x["id"], type=x["meta"]["type"], gold=x["gold"], cl=x["meta"].get("cluster") or x["meta"].get("pid")) for x in T]
ID = {q["id"]: i for i, q in enumerate(Q)}; N = len(Q); gold = np.array([q["gold"] for q in Q]); dirm = gold != 2
TW = {"str": "wk", "wk": "str"}
RUNS = sorted(os.path.basename(f)[:-9] for f in glob.glob(H + "out/g_*_sel.json") if "PERM" not in f)
FEATS = dict(row=("pair", "tgt", "twin", "cross"), col=("tgt", "twin", "cross"), con=("mod", "modx", "tgt"), sgn=("tgt", "cross"))
Y, X, conds = [], {op: {k: [] for k in ks} for op, ks in FEATS.items()}, []
for tag in RUNS:
    for r in (1, 2, 3, 4):
        ft, fr = H + f"out/{tag}_r{r}_test.json", H + f"train/{tag}_r{r}.json"
        if not (os.path.exists(ft) and os.path.exists(fr)): continue
        d = json.load(open(ft)); y = np.full(N, np.nan)
        for id_, s0 in zip(d["ids"], d["s0"]):
            i = ID[id_]; v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); y[i] = float(int(v[:2].argmax()) == gold[i])
        if np.isnan(y[dirm]).any(): continue
        c_pair, c_tt, c_ft, c_mod = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter()
        for row in json.load(open(fr)):
            p = parse(row["id"], row["type"])
            if p["op"] == "row": c_pair[(row["type"], p["tg"])] += 1
            for t in p["tg"]: c_tt[(row["type"], t)] += 1; c_ft[(p["op"], p["fam"], t)] += 1
            if p["mod"]: c_mod[(row["type"], p["mod"])] += 1
        f = {op: {k: np.zeros(N) for k in ks} for op, ks in FEATS.items()}
        for i, q in enumerate(Q):
            op, fam, ty = q["op"], q["fam"], q["type"]; twin = f"{op}|{TW[q['pol']]}|{fam}" if q["pol"] in TW else None
            cross = sum(c_ft[(o, fam, t)] for o in ("row", "col", "con", "sgn") if o != op for t in q["tg"])
            if op == "row":
                f[op]["pair"][i] = c_pair[(ty, q["tg"])]; f[op]["tgt"][i] = sum(c_tt[(ty, t)] for t in q["tg"]) - 2 * c_pair[(ty, q["tg"])]
                f[op]["twin"][i] = c_pair[(twin, q["tg"])]; f[op]["cross"][i] = cross
            elif op == "col": f[op]["tgt"][i] = c_tt[(ty, q["tg"][0])]; f[op]["twin"][i] = c_tt[(twin, q["tg"][0])]; f[op]["cross"][i] = cross
            elif op == "con":
                other = [t for t in ("con|-|C2B", "con|-|C2D") if t != ty][0]
                f[op]["mod"][i] = c_mod[(ty, q["mod"])]; f[op]["modx"][i] = c_mod[(other, q["mod"])]; f[op]["tgt"][i] = c_tt[(ty, q["tg"][0])]
            else: f[op]["tgt"][i] = c_tt[(ty, q["tg"][0])]; f[op]["cross"][i] = cross
        Y.append(y); conds.append((tag, r))
        for op in FEATS:
            for k in FEATS[op]: X[op][k].append(f[op][k])
Y = np.stack(Y, 1); C = Y.shape[1]; print(f"{len(RUNS)} runs, {C} (run, round) conditions, {int(dirm.sum())} directional test questions")
types = sorted({q["type"] for q in Q}); tyi = np.array([types.index(q["type"]) for q in Q]); cls = sorted({q["cl"] for q in Q}); cli = np.array([cls.index(q["cl"]) for q in Q])
def within(M, idx):
    """exact two-way within transform inside each type: question effects and (condition, type) effects"""
    out = np.zeros_like(M)
    for t in set(tyi[idx]):
        m = np.where(tyi[idx] == t)[0]; A = M[m]; out[m] = A - A.mean(1, keepdims=True) - A.mean(0, keepdims=True) + A.mean()
    return out
rng = np.random.default_rng(0); R = dict(runs=RUNS, conditions=C, note="development runs on test entities; question and (run, round, type) fixed effects", ops={})
for op, ks in FEATS.items():
    idx = np.where(dirm & np.array([q["op"] == op for q in Q]))[0]; yw = within(100 * Y[idx], idx); res = {}
    for name, tr in (("seen", lambda a: (a >= 1).astype(float)), ("log2", lambda a: np.log2(1 + a))):
        raw = [tr(np.stack(X[op][k], 1)[idx]) for k in ks]; Xw = [within(a, idx) for a in raw]
        G = np.array([[np.einsum("qc,qc->q", a, b) for b in Xw] for a in Xw]); g = np.array([np.einsum("qc,qc->q", a, yw) for a in Xw])    # per-question sums
        beta = np.linalg.lstsq(G.sum(2), g.sum(1), rcond=None)[0]; cq = cli[idx]; ncl = len(cls); boot = []
        Gc = np.stack([np.array([[np.bincount(cq, G[a, b], ncl) for b in range(len(ks))] for a in range(len(ks))])], 0)[0]; gc = np.array([np.bincount(cq, g[a], ncl) for a in range(len(ks))])
        for _ in range(500):
            w = np.bincount(rng.integers(0, ncl, ncl), minlength=ncl).astype(float); boot.append(np.linalg.lstsq((Gc * w).sum(2), (gc * w).sum(1), rcond=None)[0])
        boot = np.array(boot)
        res[name] = {k: dict(beta=round(float(beta[j]), 2), ci=[round(float(np.percentile(boot[:, j], 2.5)), 2), round(float(np.percentile(boot[:, j], 97.5)), 2)],
                             share_seen=round(float((np.stack(X[op][k], 1)[idx] >= 1).mean()), 3), mean_count=round(float(np.stack(X[op][k], 1)[idx].mean()), 2)) for j, k in enumerate(ks)}
    R["ops"][op] = dict(questions=int(len(idx)), mean_acc=round(float(100 * Y[idx].mean()), 1), **res)
    print(f"\n{op}: {len(idx)} questions, mean accuracy {100 * Y[idx].mean():.1f}")
    for name in ("seen", "log2"):
        for k in ks: v = res[name][k]; print(f"   {name:5s} {k:6s} {v['beta']:+6.2f} {v['ci']}   share of cells with >=1: {v['share_seen']:.2f}  mean count {v['mean_count']:.1f}")
json.dump(R, open(H + "out/g_exposure.json", "w"), indent=1)
