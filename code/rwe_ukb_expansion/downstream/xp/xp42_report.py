#!/usr/bin/env python3
"""Report of the two interventions of xp40_run.py, fixed in out/xp_prereg.json before any run. Nothing is computed for an experiment until all its evaluations exist.
Score: forced choice between the two directions on directional questions, both option orders added.
XA primary   validation entities, one-entity questions on steerable pairs: accuracy in the arm that holds the question's own side minus the arm that holds the other side.
XB primary   validation conditions, two-condition questions whose conditions lie in the same half of the level scale: own-range arm minus other-range arm,
             P = 0.5 * [(HI - LO on pairs inside the high half) + (LO - HI on pairs inside the low half)].
Intervals: 2,000 draws, held-out entity clusters (weight of a two-entity question = product of its clusters' multiplicities) and seeds resampled. Aggregates only.
Usage: python xp/xp42_report.py -> out/xp_report.json"""
import json, os, sys, collections, importlib.util, numpy as np
from scipy.stats import spearmanr
HX = os.path.dirname(os.path.abspath(__file__)) + "/"; H = os.path.dirname(HX[:-1]) + "/"; sys.argv = sys.argv[:1]
sp = importlib.util.spec_from_file_location("xp40", HX + "xp40_run.py"); r = importlib.util.module_from_spec(sp); sp.loader.exec_module(r); X = r.X
PRE = json.load(open(H + "out/xp_prereg.json")); R = {"prereg_written": PRE["written"]}; rng = np.random.default_rng(0); DRAWS = 2000
def have(exp): return all(os.path.exists(H + f"out/{exp}_{a}_s{s}_ev.json") for a in r.ARMS if r.ARMS[a] == exp for s in r.SEEDS[exp])
def clusters(S):
    cl = [list(dict.fromkeys(x["meta"]["clusters"] if "clusters" in x["meta"] else [x["meta"]["cluster"]] + ([x["meta"]["cluster_b"]] if "cluster_b" in x["meta"] else []))) for x in S]
    nm = sorted({c for c_ in cl for c in c_}); ix = {c: i for i, c in enumerate(nm)}; return np.array([ix[c[0]] for c in cl]), np.array([ix[c[1]] if len(c) == 2 else -1 for c in cl]), len(nm)
def boot(fn, c1, c2, nc, seeds):
    v = []
    for _ in range(DRAWS):
        b = np.bincount(rng.integers(0, nc, nc), minlength=nc).astype(float); w = b[c1] * np.where(c2 >= 0, b[np.maximum(c2, 0)], 1.0); v.append(fn(w, [seeds[i] for i in rng.integers(0, len(seeds), len(seeds))]))
    v = np.array(v, float); v = v[~np.isnan(v)]; return [round(float(x), 2) for x in np.percentile(v, [2.5, 97.5])], round(float(max(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())), 1 / len(v))), 4)
def est(fn, c1, c2, nc, seeds): ci, p = boot(fn, c1, c2, nc, seeds); return dict(value=round(float(fn(np.ones(len(c1)), list(seeds))), 2), ci=ci, p=p)
wm = lambda w, y, m: float((w[m] * y[m]).sum() / w[m].sum()) * 100 if w[m].sum() > 0 else np.nan
# ---------------- XA
if have("xa"):
    S = X.load_suite("xp/suite_xa.json"); gold = np.array([x["gold"] for x in S]); val = np.array([x["id"].startswith("gc|") for x in S]); row = np.array([x["meta"]["type"].startswith("row|") for x in S]); c1, c2, nc = clusters(S)
    fk = [r.fact(x) if x["meta"]["type"].startswith("row|") else (None, None) for x in S]; st = np.array([k in r.STEERSET for k, _ in fk]); side = np.array(["A" if (k in r.STEERSET and s == k[1][0]) else "B" if (k in r.STEERSET and s == k[1][1]) else "-" for k, s in fk])
    SD = r.SEEDS["xa"]; Y = {(a, s): X.scores(f"xa_{a}_s{s}_ev", S) for a in ("TA", "TB") for s in SD}; C = {k: (v[0] == gold).astype(float) for k, v in Y.items()}; NONE = {k: (v[1] == 2).astype(float) for k, v in Y.items()}
    mean = lambda D, a, sd: np.mean([D[(a, s)] for s in sd], 0); out = {}
    for u, um in (("validation entities", val), ("test entities", ~val)):
        mA, mB = um & st & (side == "A") & (gold != 2), um & st & (side == "B") & (gold != 2); m = mA | mB
        def steer(w, sd): ta, tb = mean(C, "TA", sd), mean(C, "TB", sd); own = np.where(side == "A", ta, tb); oth = np.where(side == "A", tb, ta); return wm(w, own - oth, m)
        o = {"questions": int(m.sum()), "own side minus other side": est(steer, c1, c2, nc, SD), "side A questions: TA minus TB": est(lambda w, sd: wm(w, mean(C, "TA", sd) - mean(C, "TB", sd), mA), c1, c2, nc, SD),
             "side B questions: TB minus TA": est(lambda w, sd: wm(w, mean(C, "TB", sd) - mean(C, "TA", sd), mB), c1, c2, nc, SD),
             "accuracy": {f"{a} on side {s_}": round(wm(np.ones(len(S)), mean(C, a, SD), mm), 1) for a in ("TA", "TB") for s_, mm in (("A", mA), ("B", mB))}, "by seed": [round(steer(np.ones(len(S)), [s]), 1) for s in SD]}
        mn = um & st & (gold == 2)
        if mn.any(): o["steerable pairs, answer 'no clear difference': share saying so"] = {a: round(wm(np.ones(len(S)), mean(NONE, a, SD), mn), 1) for a in ("TA", "TB")}
        out[u] = o
    ms = val & row & ~st & (gold != 2); mc = val & ~row & (gold != 2)
    out["spillover (validation entities)"] = {"other one-entity questions: TA minus TB": est(lambda w, sd: wm(w, mean(C, "TA", sd) - mean(C, "TB", sd), ms), c1, c2, nc, SD), "two-entity questions: TA minus TB": est(lambda w, sd: wm(w, mean(C, "TA", sd) - mean(C, "TB", sd), mc), c1, c2, nc, SD),
                                           "level": {"other one-entity": round(wm(np.ones(len(S)), (mean(C, "TA", SD) + mean(C, "TB", SD)) / 2, ms), 1), "two-entity": round(wm(np.ones(len(S)), (mean(C, "TA", SD) + mean(C, "TB", SD)) / 2, mc), 1)}}
    e = out["validation entities"]["own side minus other side"]; out["primary"] = dict(e, supported=bool(e["ci"][0] > 0), predicted=PRE["xa"]["prediction"]); R["xa"] = out
else: R["xa"] = "grid incomplete, nothing reported"
# ---------------- XB
if have("xb"):
    S = X.load_suite("xp/suite_xb.json"); gold = np.array([x["gold"] for x in S]); val = np.array([x["id"].startswith("gc|") for x in S]); op = np.array([x["meta"]["type"].split("|")[0] for x in S]); c1, c2, nc = clusters(S)
    half = lambda p: None if r.level(p) is None else ("H" if r.level(p) >= r.CUT else "L")
    grp = np.array(["".join(sorted(half(x["meta"]["pid"]) + half(x["meta"]["pid_b"]))) if op[i] == "col" else (half(x["meta"]["pid"]) or "-") for i, x in enumerate(S)])
    SD = r.SEEDS["xb"]; ARM = ("LO", "HI", "MX"); Y = {(a, s): X.scores(f"xb_{a}_s{s}_ev", S) for a in ARM for s in SD}; C = {k: (v[0] == gold).astype(float) for k, v in Y.items()}; TOP = {k: (v[1] == 0).astype(float) for k, v in Y.items()}
    base = {True: X.scores("gr_BASE_test", S)[0], False: X.scores("g_test_base", S)[0]}; B = np.where(val, base[True], base[False]) == gold
    mean = lambda D, a, sd: np.mean([D[(a, s)] for s in sd], 0); out = {}
    for u, um in (("validation conditions", val), ("test conditions", ~val)):
        d = um & (op == "col") & (gold != 2); mHH, mLL, mHL = d & (grp == "HH"), d & (grp == "LL"), d & (grp == "HL")
        pen = lambda w, sd: 0.5 * ((wm(w, mean(C, "HI", sd) - mean(C, "LO", sd), mHH)) + (wm(w, mean(C, "LO", sd) - mean(C, "HI", sd), mLL)))
        o = {"questions": {"both high": int(mHH.sum()), "both low": int(mLL.sum()), "one of each": int(mHL.sum())}, "own range minus other range (P)": est(pen, c1, c2, nc, SD),
             "both high: HI minus LO": est(lambda w, sd: wm(w, mean(C, "HI", sd) - mean(C, "LO", sd), mHH), c1, c2, nc, SD), "both low: LO minus HI": est(lambda w, sd: wm(w, mean(C, "LO", sd) - mean(C, "HI", sd), mLL), c1, c2, nc, SD),
             "one of each: MX minus mean of LO and HI": est(lambda w, sd: wm(w, mean(C, "MX", sd) - (mean(C, "LO", sd) + mean(C, "HI", sd)) / 2, mHL), c1, c2, nc, SD),
             "all pairs: MX minus mean of LO and HI": est(lambda w, sd: wm(w, mean(C, "MX", sd) - (mean(C, "LO", sd) + mean(C, "HI", sd)) / 2, d), c1, c2, nc, SD),
             "accuracy": {g_: dict(untrained=round(wm(np.ones(len(S)), B.astype(float), m_), 1), **{a: round(wm(np.ones(len(S)), mean(C, a, SD), m_), 1) for a in ARM}) for g_, m_ in (("both high", mHH), ("both low", mLL), ("one of each", mHL), ("all", d))},
             "P by seed": [round(pen(np.ones(len(S)), [s]), 1) for s in SD]}
        # implied level of every unseen condition per arm (share of its two-condition questions on which the model calls it the stronger one), against the cohort
        pol = np.array([x["meta"]["type"].split("|")[1] if op[i] == "col" else "-" for i, x in enumerate(S)]); strong = np.where(pol == "str", gold, 1 - gold); ents = sorted({x["meta"]["pid"] for i, x in enumerate(S) if d[i]} | {x["meta"]["pid_b"] for i, x in enumerate(S) if d[i]})
        p1 = np.array([x["meta"]["pid"] for x in S]); p2 = np.array([x["meta"].get("pid_b", "") for x in S]); imp = {}
        for a in ARM + ("cohort",):
            v = []
            for e in ents:
                m1, m2 = d & (p1 == e), d & (p2 == e)
                if a == "cohort": v.append(float(np.concatenate([strong[m1] == 0, strong[m2] == 1]).mean()))
                else: said = np.mean([np.where(pol == "str", Y[(a, s)][0], 1 - Y[(a, s)][0]) for s in SD], 0); v.append(float(np.concatenate([1 - said[m1], said[m2]]).mean()))
            imp[a] = v
        o["Spearman of the implied level of unseen conditions with the cohort"] = {a: round(float(spearmanr(imp[a], imp["cohort"])[0]), 2) for a in ARM}; o["unseen conditions"] = len(ents)
        sg = um & (op == "sgn")
        if sg.any(): o["single-effect questions"] = {f"unseen condition in the {n} half": dict(n=int((sg & (grp == h_)).sum()), share_of_answers_in_top_category={a: round(wm(np.ones(len(S)), mean(TOP, a, SD), sg & (grp == h_)), 1) for a in ARM}, cohort_share_top=round(100 * float((gold[sg & (grp == h_)] == 0).mean()), 1),
                                              forced_choice={a: round(wm(np.ones(len(S)), mean(C, a, SD), sg & (grp == h_) & (gold != 2)), 1) for a in ARM}) for n, h_ in (("high", "H"), ("low", "L"))}
        out[u] = o
    e = out["validation conditions"]["own range minus other range (P)"]; out["primary"] = dict(e, reading=("range matters" if e["ci"][0] > 0 else "no detectable range effect" if abs(e["value"]) < 3 else "unclear"), predicted=PRE["xb"]["prediction"]); R["xb"] = out
else: R["xb"] = "grid incomplete, nothing reported"
json.dump(R, open(H + "out/xp_report.json", "w"), indent=1); print(json.dumps(R, indent=1))
