#!/usr/bin/env python3
"""xp61 (2026-12-18, from finished runs): which question FORM lifts which. Designed training sets of the same size (1,800 questions, 300 steps, training entities only):
    W row only (one entity, two targets) | X col only (one target, two entities) | E single effect only (size or sign of one effect)
    WX row + col | WXE row + col + single effect | WXS row + col + effect modification (600 group questions)
Scored on test entities never trained on (suite.json sets ukb_test_within = row, ukb_test_cross = col, sub_test = effect modification; suite_eff.json eff_test = single effect).
Forced choice between the two directions on directional questions, printed order (these older runs have one order only where s1 is absent). Entity clusters resampled, 2,000 draws.
Usage: python xp/xp61_operator_matrix.py -> out/xp_operator_matrix.json"""
import sys, os, json, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0]); import xp_common as X
H = X.H; S = X.load_suite("suite.json"); E = X.load_suite("suite_eff.json")
TEST = {"row": (S, "ukb_test_within", ""), "col": (S, "ukb_test_cross", ""), "effect modification": (S, "sub_test", ""), "single effect": (E, "eff_test", "eff_")}
ARMS = [("untrained", ["base"]), ("row only", ["div_F_W"]), ("col only", ["div_F_X"]), ("single effect only", ["div_F_E"]), ("row + col", ["div_F_WX", "div_F_WX_r1"]), ("row + col + single effect", ["div_F_WXE", "div_F_WXE_r1"]), ("row + col + effect modification", ["div_F_WXS", "div_F_WXS_s1"])]
rng = np.random.default_rng(0); R = {}; print(f"{'trained on':34s}" + "".join(f"{t:>26s}" for t in TEST))
cache = {}
for t, (SU, st, pre) in TEST.items():
    I = [i for i, x in enumerate(SU) if x["set"] == st and int(x["gold"]) != 2]; gold = np.array([int(SU[i]["gold"]) for i in I]); cl = [SU[i]["meta"].get("clusters") or [SU[i]["meta"].get("cluster")] for i in I]; nm = sorted({str(c) for c_ in cl for c in c_}); ix = {c: k for k, c in enumerate(nm)}
    c1 = np.array([ix[str(c[0])] for c in cl]); c2 = np.array([ix[str(c[1])] if len(c) > 1 else -1 for c in cl]); W = []
    for _ in range(2000): b = np.bincount(rng.integers(0, len(nm), len(nm)), minlength=len(nm)).astype(float); W.append(b[c1] * np.where(c2 >= 0, b[np.maximum(c2, 0)], 1.0))
    cache[t] = (I, gold, W)
for name, runs in ARMS:
    row = {}; line = f"{name:34s}"
    for t, (SU, st, pre) in TEST.items():
        I, gold, W = cache[t]; ys = []
        for r in runs:
            f = H + f"out/{pre}{r}.json"
            if not os.path.exists(f): continue
            ch = X.scores(f"{pre}{r}", SU)[0][I]
            if (ch < 0).any(): continue
            ys.append((ch == gold).astype(float))
        if not ys: row[t] = None; line += f"{'-':>26s}"; continue
        y = np.mean(ys, 0); b = cache[t + "|base"] if name != "untrained" else None
        if name == "untrained": cache[t + "|base"] = y; row[t] = dict(value=round(100 * y.mean(), 1), n=len(I)); line += f"{100*y.mean():>20.1f}      "
        else:
            d = y - b; bs = [100 * (w * d).sum() / w.sum() for w in W if w.sum() > 0]; lo, hi = np.percentile(bs, [2.5, 97.5]); row[t] = dict(value=round(100 * y.mean(), 1), gain=round(100 * d.mean(), 1), ci=[round(lo, 1), round(hi, 1)], runs=len(ys)); line += f"{100*y.mean():>8.1f} {100*d.mean():+6.1f} [{lo:+5.1f},{hi:+5.1f}]"
    R[name] = row; print(line)
print("questions:", {t: len(cache[t][0]) for t in TEST})
json.dump(R, open(H + "out/xp_operator_matrix.json", "w"), indent=1)
