#!/usr/bin/env python3
"""xp31 (exploratory, 2026-12-17): natural experiment on the LEVEL RANGE of the training conditions, from the finished diversity grids (ge_FEW / ge_MID, gf_K12 / gf_K24 / gf_K40:
600 answers about a hash-chosen subset of 8 to 40 training conditions; 26 runs, scored on validation conditions). Level and halves as in xp40_run.py.
For a two-condition question whose conditions both lie in the HIGH (LOW) half, x = share of the run's training conditions in that same half.
Fit: forced-choice correct ~ beta * x with question fixed effects and run fixed effects (two-way within transform on the complete panel).
beta * 0.1 = points of accuracy when one tenth more of the training conditions come from the pair's own half. Intervals: entity clusters resampled (1,000 draws).
Also: accuracy of each unseen condition against the distance of its level to the nearest training condition of the run (question and run fixed effects).
Usage: python xp/xp31_range_natural.py -> out/xp_range_natural.json"""
import sys, os, json, glob, importlib.util, numpy as np
HX = os.path.dirname(os.path.abspath(__file__)) + "/"; H = os.path.dirname(HX[:-1]) + "/"; sys.argv = sys.argv[:1]
sp = importlib.util.spec_from_file_location("xp40", HX + "xp40_run.py"); r = importlib.util.module_from_spec(sp); sp.loader.exec_module(r); X = r.X
S = X.load_suite("suite_gconf.json"); I = [i for i, x in enumerate(S) if x["meta"]["type"].split("|")[0] == "col" and x["meta"]["type"].split("|")[2] in r.FAMS and x["gold"] != 2]; gold = np.array([S[i]["gold"] for i in I])
l1 = np.array([r.level(S[i]["meta"]["pid"]) for i in I]); l2 = np.array([r.level(S[i]["meta"]["pid_b"]) for i in I]); grp = np.array(["".join(sorted(("H" if a >= r.CUT else "L") + ("H" if b >= r.CUT else "L"))) for a, b in zip(l1, l2)])
cl = [S[i]["meta"]["clusters"] for i in I]; nm = sorted({c for c_ in cl for c in c_}); ix = {c: i for i, c in enumerate(nm)}; c1 = np.array([ix[c[0]] for c in cl]); c2 = np.array([ix[c[1]] if len(c) == 2 else -1 for c in cl])
runs = sorted(os.path.basename(f)[:-9] for f in glob.glob(H + "out/g[ef]_*_sel.json")); Y, SH, NEAR, tags = [], [], [], []
for t in runs:
    sel = json.load(open(H + f"out/{t}_sel.json")); sub = [p for p in sel.get("subset", []) if p in r.LEV]
    if not sub or len(sub) >= 59 or not os.path.exists(H + f"out/{t}_test.json"): continue
    y = (X.scores(f"{t}_test", S)[0][I] == gold).astype(float); L = np.array([r.LEV[p] for p in sub]); sh = float((L >= r.CUT).mean())
    Y.append(y); SH.append(np.where(grp == "HH", sh, np.where(grp == "LL", 1 - sh, np.nan))); NEAR.append(np.maximum(np.abs(l1[:, None] - L[None]).min(1), np.abs(l2[:, None] - L[None]).min(1))); tags.append((t, len(sub), round(sh, 2)))
Y = np.stack(Y, 1) * 100; SH = np.stack(SH, 1); NEAR = np.stack(NEAR, 1); print(len(tags), "runs; share of training conditions in the high half:", sorted(s for _, _, s in tags)); print("pairs:", {g: int((grp == g).sum()) for g in ("HH", "LL", "HL")})
def tw(M): return M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
rng = np.random.default_rng(0)
def fit(xm, m):
    yw, xw = tw(Y[m]), tw(xm[m]); num = (xw * yw).sum(1); den = (xw * xw).sum(1); b = num.sum() / den.sum(); bs = []
    for _ in range(1000):
        w = np.bincount(rng.integers(0, len(nm), len(nm)), minlength=len(nm)).astype(float); ww = (w[c1] * np.where(c2 >= 0, w[np.maximum(c2, 0)], 1.0))[m]; bs.append((ww * num).sum() / (ww * den).sum())
    return float(b), [float(v) for v in np.percentile(bs, [2.5, 97.5])]
m = np.isin(grp, ["HH", "LL"]); b, ci = fit(SH, m); R = {"runs": len(tags), "own_half_share": dict(points_per_tenth=round(b / 10, 2), ci=[round(c / 10, 2) for c in ci], spread_of_share=[min(s for _, _, s in tags), max(s for _, _, s in tags)])}
print("own-half share of the training conditions: points per +0.1:", R["own_half_share"])
lo = [j for j, (_, _, s) in enumerate(tags) if s <= np.quantile([s for _, _, s in tags], 1 / 3)]; hi = [j for j, (_, _, s) in enumerate(tags) if s >= np.quantile([s for _, _, s in tags], 2 / 3)]
R["raw"] = {g: {"runs with few high conditions": round(float(Y[grp == g][:, lo].mean()), 1), "runs with many high conditions": round(float(Y[grp == g][:, hi].mean()), 1)} for g in ("HH", "LL", "HL")}; print("raw accuracy:", R["raw"])
b2, ci2 = fit(NEAR, np.ones(len(I), bool)); R["distance_to_nearest_training_level"] = dict(points_per_tenth_of_the_scale=round(b2 / 10, 2), ci=[round(c / 10, 2) for c in ci2], mean_distance=round(float(NEAR.mean()), 3), p90_distance=round(float(np.quantile(NEAR, .9)), 3)); print("distance of the farther condition to the nearest training level: points per +0.1:", R["distance_to_nearest_training_level"])
json.dump(R, open(H + "out/xp_range_natural.json", "w"), indent=1)
