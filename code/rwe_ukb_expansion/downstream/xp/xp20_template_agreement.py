#!/usr/bin/env python3
"""xp20 (exploratory, 2026-12-17): does an unseen entity's answer improve because the training set holds THE SAME QUESTION ABOUT OTHER ENTITIES WITH THE SAME ANSWER?
Unit: held-out question x (run, round) of the development loops (g_*, gs_* on test entities; gc_* on validation entities), 300 to 1,200 answers per model.
For a one-entity question q with template k (type + the targets / modifier it names, xp_common.tkey) and true winner w, count in the model's training set
    sup = answers on template k (about training entities) whose winner is w      con = ... whose winner is the other option      non = ... 'no clear difference'
State of (q, model): S majority supports (sup > con), C majority contradicts (con > sup), T tie, N only 'none' answers, A template absent (reference).
Fit: forced-choice correct ~ state dummies with question fixed effects and (condition, type) fixed effects (exact two-way within transform inside each type, as g40).
A question's difficulty and a model's level cannot produce a coefficient. Intervals: held-out entity clusters resampled (500 draws). Runs with permuted answers are left out.
Usage: python xp20_template_agreement.py -> out/xp_template_agreement.json"""
import sys, json, os, glob, collections, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0]); import xp_common as X
H = X.H; PID = {x["id"]: x for x in X.pool()}
def win(x): return None if x["gold"] == 2 else (X.opts(x)[x["gold"]] if x["meta"]["type"].split("|")[0] != "sgn" else str(x["gold"]))
PK = {i: (X.tkey(x), win(x)) for i, x in PID.items()}
SUITES = {"test": X.load_suite("suite_gtest.json"), "val": X.load_suite("suite_gconf.json")}; SID = {u: {x["id"]: i for i, x in enumerate(S)} for u, S in SUITES.items()}
OUT = {}
for u, S in SUITES.items():
    N = len(S); gold = np.array([x["gold"] for x in S]); op = np.array([x["meta"]["type"].split("|")[0] for x in S]); ty = [x["meta"]["type"] for x in S]; types = sorted(set(ty)); tyi = np.array([types.index(t) for t in ty])
    key = [X.tkey(x) for x in S]; w = [win(x) for x in S]; oth = [None if x["gold"] == 2 else (X.opts(x)[1 - x["gold"]] if op[i] != "sgn" else str(1 - x["gold"])) for i, x in enumerate(S)]
    cl = [x["meta"]["clusters"] if "clusters" in x["meta"] else [x["meta"]["cluster"]] for x in S]; cls = sorted({c[0] for c in cl}); cli = np.array([cls.index(c[0]) for c in cl])
    Y, ST, DIFF, conds = [], [], [], []
    for ft in sorted(glob.glob(H + "out/g*_r?_test.json")):
        tag, r = os.path.basename(ft)[:-10].rsplit("_r", 1); fr = H + f"train/{tag}_r{r}.json"
        if "PERM" in tag or not os.path.exists(fr): continue
        d = json.load(open(ft))
        if d["ids"][0] not in SID[u]: continue
        y = np.full(N, np.nan)
        for id_, s0 in zip(d["ids"], d["s0"]):
            i = SID[u][id_]; v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); y[i] = float(int(v[:2].argmax()) == gold[i])
        if np.isnan(y[gold != 2]).any(): continue
        cnt = collections.defaultdict(collections.Counter)
        for row in json.load(open(fr)):
            if row["id"] in PK: k, ww = PK[row["id"]]; cnt[k][ww] += 1
        st = np.zeros(N, dtype="U1"); df = np.zeros(N)
        for i in range(N):
            c = cnt.get(key[i]); 
            if not c: st[i] = "A"; continue
            s, k_, n_ = c[w[i]], c[oth[i]], c[None]; df[i] = s - k_
            st[i] = "S" if s > k_ else "C" if k_ > s else "T" if s > 0 else "N"
        Y.append(y); ST.append(st); DIFF.append(df); conds.append((tag, int(r)))
    Y = np.stack(Y, 1); ST = np.stack(ST, 1); DIFF = np.stack(DIFF, 1); C = Y.shape[1]; rng = np.random.default_rng(0); res = {"conditions": C, "runs": len({t for t, _ in conds})}
    def within(M, idx):
        out = np.zeros_like(M)
        for t in set(tyi[idx]):
            m = np.where(tyi[idx] == t)[0]; A = M[m]; out[m] = A - A.mean(1, keepdims=True) - A.mean(0, keepdims=True) + A.mean()
        return out
    for o in ("row", "sgn", "con"):
        idx = np.where((gold != 2) & (op == o))[0]
        if len(idx) < 30: continue
        yw = within(100 * Y[idx], idx); ks = ["S", "C", "T", "N"]; Xw = [within((ST[idx] == k).astype(float), idx) for k in ks]
        G = np.array([[np.einsum("qc,qc->q", a, b) for b in Xw] for a in Xw]); g = np.array([np.einsum("qc,qc->q", a, yw) for a in Xw]); keep = [j for j in range(4) if G[j, j].sum() > 1e-6]
        sol = lambda Gm, gv: np.linalg.lstsq(Gm[np.ix_(keep, keep)], gv[keep], rcond=None)[0]; beta = sol(G.sum(2), g.sum(1)); cq = cli[idx]; ncl = len(cls)
        Gc = np.array([[np.bincount(cq, G[a, b], ncl) for b in range(4)] for a in range(4)]); gc = np.array([np.bincount(cq, g[a], ncl) for a in range(4)]); boot = []
        for _ in range(500):
            ww = np.bincount(rng.integers(0, ncl, ncl), minlength=ncl).astype(float); boot.append(sol((Gc * ww).sum(2), (gc * ww).sum(1)))
        boot = np.array(boot); raw = {k: (100 * Y[idx][ST[idx] == k].mean() if (ST[idx] == k).any() else None) for k in ks + ["A"]}; sh = {k: float((ST[idx] == k).mean()) for k in ks + ["A"]}
        r = {ks[j]: dict(beta=round(float(beta[n]), 2), ci=[round(float(np.percentile(boot[:, n], 2.5)), 2), round(float(np.percentile(boot[:, n], 97.5)), 2)]) for n, j in enumerate(keep)}
        r["support_minus_contradict"] = dict(beta=round(float(beta[keep.index(0)] - beta[keep.index(1)]), 2), ci=[round(float(x), 2) for x in np.percentile(boot[:, keep.index(0)] - boot[:, keep.index(1)], [2.5, 97.5])]) if 0 in keep and 1 in keep else None
        # dose-response: sup minus con in bins, same fixed effects
        bins = [(-99, -3), (-2, -1), (1, 2), (3, 5), (6, 99)]; Dw = [within(((DIFF[idx] >= a) & (DIFF[idx] <= b) & (ST[idx] != "A")).astype(float), idx) for a, b in bins]
        G2 = np.array([[np.einsum("qc,qc->q", a, b).sum() for b in Dw] for a in Dw]); g2 = np.array([np.einsum("qc,qc->q", a, yw).sum() for a in Dw]); kp = [j for j in range(len(bins)) if G2[j, j] > 1e-6]
        b2 = np.linalg.lstsq(G2[np.ix_(kp, kp)], g2[kp], rcond=None)[0]; r["dose"] = {f"{bins[j][0]}..{bins[j][1]}": dict(beta=round(float(b2[n]), 2), share=round(float(((DIFF[idx] >= bins[j][0]) & (DIFF[idx] <= bins[j][1]) & (ST[idx] != "A")).mean()), 3)) for n, j in enumerate(kp)}
        r["raw_accuracy_by_state"] = {k: (None if v is None else round(v, 1)) for k, v in raw.items()}; r["share_of_units"] = {k: round(v, 3) for k, v in sh.items()}; r["questions"] = int(len(idx)); res[o] = r
        print(f"\n[{u}] {o}: {len(idx)} directional questions x {C} models")
        print("   share of (question, model) units:", r["share_of_units"]); print("   raw accuracy by state:", r["raw_accuracy_by_state"])
        print("   points against 'template absent' (question + model-by-type fixed effects):", {k: (v["beta"], v["ci"]) for k, v in r.items() if k in ks}); print("   support minus contradict:", r["support_minus_contradict"]); print("   dose (supporting minus contradicting answers):", r["dose"])
    OUT[u] = res
json.dump(OUT, open(H + "out/xp_template_agreement.json", "w"), indent=1)
