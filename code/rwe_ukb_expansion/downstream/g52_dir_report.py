#!/usr/bin/env python3
"""Report of the direction-steered acquisition experiment, exactly as pre-registered in out/g_dir_prereg.json (written before any gd_* run existed).
Nothing is computed until all 30 evaluations exist. Score: forced choice between the two directions (both option orders added) on directional questions of the
confirmatory test (validation entities), per question type; 'macro' = mean over the scored types with at least 10 such questions inside the mask in use.
In-direction mask of (split, half): validation questions whose targets all lie in that half of the target names (g50_dir_run.half).
PRIMARY 1 steering   S = mean over the 6 (split, half) of macro[ DIR(split, half) - DIR(split, other half) ] on the questions of (split, half)
PRIMARY 2 directed   G = mean over the 6 (split, half) of macro[ DIR(split, half) - BAL ] on the questions of (split, half)
PRIMARY 3 coverage   K = macro[ COV - BAL ] on all questions
Secondary: cost = mean macro[ DIR(split, other half) - BAL ] on the questions of (split, half) | label control on split 1: macro[ DIR - PERM ] and macro[ PERM - BAL ]
on the questions of the trained half | S and G by operator (the map predicts sgn and row large, con smaller, col zero) | DIR - BAL on all questions |
the map's own predictions (same formula as the selection rule, question metadata only) and the rank correlation of predicted and observed S over types.
Intervals: 2,000 draws; validation clusters resampled (question weight = product of the multiplicities of its distinct clusters) and the three training seeds
resampled within each arm in the same draw. Two-sided bootstrap p, Holm over the three primaries. Aggregates only. Usage: python g52_dir_report.py"""
import json, os, sys, collections, importlib.util, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"
spec = importlib.util.spec_from_file_location("g50", H + "g50_dir_run.py"); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
SEEDS, SPLITS, HS, O = g.SEEDS, g.SPLITS, ("A", "B"), {"A": "B", "B": "A"}
ARMS = ["BAL", "COV"] + [f"DIR{j}{h}" for j in SPLITS for h in HS] + [f"PERM1{h}" for h in HS]
missing = [f"gd_{a}_s{s}" for a in ARMS for s in SEEDS if not os.path.exists(H + f"out/gd_{a}_s{s}_test.json")]
if missing: print(f"grid incomplete: {len(missing)} of {len(ARMS) * len(SEEDS)} evaluations missing, nothing is reported", missing[:6]); sys.exit(1)
C = json.load(open(H + "suite_gconf.json")); ST = json.load(open(H + "out/g_conf_types.json"))["scored_types"]; ID = {x["id"]: i for i, x in enumerate(C)}; N = len(C)
gold = np.array([x["gold"] for x in C]); typ = np.array([ST.index(x["meta"]["type"]) if x["meta"]["type"] in ST else -1 for x in C]); dirm = (gold != 2) & (typ >= 0)
SG = [g.sig(x["id"], x["meta"]["type"]) for x in C]; OP = [x["meta"]["type"].split("|")[0] for x in C]
CL = [x["meta"]["clusters"] for x in C]; names = sorted({c for cs in CL for c in cs}); cx = {c: i for i, c in enumerate(names)}; NC = len(names)
c1 = np.array([cx[cs[0]] for cs in CL]); c2 = np.array([cx[cs[1]] if len(cs) == 2 else -1 for cs in CL])
def load(name):
    d = json.load(open(H + f"out/{name}.json")); fc = np.zeros(N); seen = np.zeros(N, bool)
    for id_, s0 in zip(d["ids"], d["s0"]):
        i = ID[id_]; v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); fc[i] = float(int(v[:2].argmax()) == gold[i]); seen[i] = True
    assert seen.all(), name; return fc
R = np.stack([load(f"gd_{a}_s{s}_test") for a in ARMS for s in SEEDS]); RI = {(a, k): i * len(SEEDS) + k for i, a in enumerate(ARMS) for k in range(len(SEEDS))}
MASKS = {"all": dirm}
for j in SPLITS:
    for h in HS: MASKS[(j, h)] = dirm & np.array([g.in_dir(OP[i], SG[i], j, h) for i in range(N)])
TMk = {m: np.stack([(typ == k) & v for k in range(len(ST))]).astype(float) for m, v in MASKS.items()}; OKT = {m: TMk[m].sum(1) >= 10 for m in MASKS}
def tmeans(w):
    """per mask: (types x runs) weighted accuracy"""
    out = {}
    for m in MASKS: A = TMk[m] * w; den = A.sum(1, keepdims=True); out[m] = 100 * (A @ R.T) / np.maximum(den, 1e-12); out[m][den[:, 0] <= 0] = np.nan
    return out
def arm(tm, m, a, pick): return np.mean([tm[m][:, RI[(a, k)]] for k in pick[a]], 0)                      # types vector, seeds averaged
def mac(v, m, op=None):
    ok = OKT[m] & ~np.isnan(v) & (np.array([t.startswith(op) for t in ST]) if op else True); return float(v[ok].mean()) if ok.any() else np.nan
def stats(w, pick):
    tm = tmeans(w); o = {}; S, G, CO = [], [], []; byop = collections.defaultdict(lambda: collections.defaultdict(list)); types_S = []
    for j in SPLITS:
        for h in HS:
            m = (j, h); own, oth, bal = arm(tm, m, f"DIR{j}{h}", pick), arm(tm, m, f"DIR{j}{O[h]}", pick), arm(tm, m, "BAL", pick)
            S.append(mac(own - oth, m)); G.append(mac(own - bal, m)); CO.append(mac(oth - bal, m)); d = own - oth; d[~OKT[m]] = np.nan; types_S.append(d)
            for op in ("row", "col", "con", "sgn"): byop["S"][op].append(mac(own - oth, m, op)); byop["G"][op].append(mac(own - bal, m, op))
    o["S"], o["G"], o["cost"] = np.mean(S), np.mean(G), np.mean(CO)
    bal, cov = arm(tm, "all", "BAL", pick), arm(tm, "all", "COV", pick); o["K"] = mac(cov - bal, "all"); o["BAL"] = mac(bal, "all"); o["COV"] = mac(cov, "all")
    o["DIR_all_minus_BAL"] = np.mean([mac(arm(tm, "all", f"DIR{j}{h}", pick) - bal, "all") for j in SPLITS for h in HS])
    o["label_DIR_minus_PERM"] = np.mean([mac(arm(tm, (1, h), f"DIR1{h}", pick) - arm(tm, (1, h), f"PERM1{h}", pick), (1, h)) for h in HS])
    o["label_PERM_minus_BAL"] = np.mean([mac(arm(tm, (1, h), f"PERM1{h}", pick) - arm(tm, (1, h), "BAL", pick), (1, h)) for h in HS])
    for k in ("S", "G"):
        for op in ("row", "col", "con", "sgn"): o[f"{k}_{op}"] = float(np.nanmean(byop[k][op]))
    return o, np.nanmean(np.stack(types_S), 0)
ONE = np.ones(N); FULL = {a: list(range(len(SEEDS))) for a in ARMS}; point, typeS = stats(ONE, FULL)
rng = np.random.default_rng(0); B = collections.defaultdict(list)
for _ in range(2000):
    b = np.bincount(rng.integers(0, NC, NC), minlength=NC).astype(float); w = b[c1] * np.where(c2 >= 0, b[np.maximum(c2, 0)], 1.0)
    o, _t = stats(w, {a: list(rng.integers(0, len(SEEDS), len(SEEDS))) for a in ARMS})
    for k, v in o.items(): B[k].append(v)
def summ(k):
    v = np.array(B[k]); v = v[~np.isnan(v)]; p = 2 * min((v <= 0).mean(), (v >= 0).mean()); return dict(value=round(point[k], 2), ci=[round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)], p=round(float(min(1.0, max(p, 1 / len(v)))), 4))
OUT = {k: summ(k) for k in point}; prim = ["S", "G", "K"]; order = sorted(prim, key=lambda k: OUT[k]["p"]); adj = 0.0
for i, k in enumerate(order): adj = max(adj, min(1.0, OUT[k]["p"] * (len(prim) - i))); OUT[k]["p_holm"] = round(adj, 4); OUT[k]["supported"] = bool(adj < 0.05 and OUT[k]["value"] > 0)
# the map's own predictions for the selections that were run (question metadata only)
def predicted(ix):
    by = collections.defaultdict(list)
    for i in ix: by[g.POOL[i]["meta"]["type"]].append(g.SIG[i])
    cn = {t: g.counts(t.split("|")[0], s) for t, s in by.items()}; return np.array([g.pred(OP[i], SG[i], *cn[C[i]["meta"]["type"]]) if C[i]["meta"]["type"] in cn else 0.0 for i in range(N)])
def tvec(v, m): A = TMk[m]; return (A @ v) / np.maximum(A.sum(1), 1e-12)
PB = np.mean([predicted(g.select("BAL", s)[0]) for s in SEEDS], 0); PC = np.mean([predicted(g.select("COV", s)[0]) for s in SEEDS], 0); pS, pG, ptypes = [], [], []
for j in SPLITS:
    P = {h: np.mean([predicted(g.select("DIR", s, j, h)[0]) for s in SEEDS], 0) for h in HS}
    for h in HS: m = (j, h); d = tvec(P[h] - P[O[h]], m); pS.append(mac(d, m)); pG.append(mac(tvec(P[h] - PB, m), m)); d[~OKT[m]] = np.nan; ptypes.append(d)
ptype = np.nanmean(np.stack(ptypes), 0); ok = ~np.isnan(ptype) & ~np.isnan(typeS)
rank = lambda x: np.argsort(np.argsort(x)).astype(float); rho = float(np.corrcoef(rank(ptype[ok]), rank(typeS[ok]))[0, 1])
OUT["map_prediction"] = dict(S=round(float(np.mean(pS)), 2), G=round(float(np.mean(pG)), 2), K=round(mac(tvec(PC - PB, "all"), "all"), 2), spearman_types_S=round(rho, 2), types=int(ok.sum()))
OUT["types_S"] = {ST[k]: dict(observed=round(float(typeS[k]), 1), predicted=round(float(ptype[k]), 1)) for k in range(len(ST)) if ok[k]}
OUT["questions"] = {str(m): int(v.sum()) for m, v in MASKS.items()}; OUT["by_seed_all"] = {a: [round(mac(tmeans(ONE)["all"][:, RI[(a, k)]], "all"), 1) for k in range(len(SEEDS))] for a in ("BAL", "COV")}
json.dump(OUT, open(H + "out/g_dir_report.json", "w"), indent=1)
L = [f"Direction-steered acquisition, 300 answers, {len(SEEDS)} seeds per arm, {int(dirm.sum())} directional validation questions, {len(ST)} types",
     f"PRIMARY 1 steering  own - other direction on own questions : {OUT['S']['value']:+.2f} {OUT['S']['ci']}  p {OUT['S']['p']} holm {OUT['S']['p_holm']}  supported {OUT['S']['supported']}   map predicted {OUT['map_prediction']['S']:+.2f}",
     f"PRIMARY 2 directed  own direction - BAL on own questions   : {OUT['G']['value']:+.2f} {OUT['G']['ci']}  p {OUT['G']['p']} holm {OUT['G']['p_holm']}  supported {OUT['G']['supported']}   map predicted {OUT['map_prediction']['G']:+.2f}",
     f"PRIMARY 3 coverage  COV - BAL on all questions             : {OUT['K']['value']:+.2f} {OUT['K']['ci']}  p {OUT['K']['p']} holm {OUT['K']['p_holm']}  supported {OUT['K']['supported']}   map predicted {OUT['map_prediction']['K']:+.2f}   (BAL {OUT['BAL']['value']}, COV {OUT['COV']['value']})",
     f"cost: other direction - BAL on own questions {OUT['cost']['value']:+.2f} {OUT['cost']['ci']} | DIR - BAL on all questions {OUT['DIR_all_minus_BAL']['value']:+.2f} {OUT['DIR_all_minus_BAL']['ci']}",
     f"label control (split 1): DIR - PERM {OUT['label_DIR_minus_PERM']['value']:+.2f} {OUT['label_DIR_minus_PERM']['ci']} | PERM - BAL {OUT['label_PERM_minus_BAL']['value']:+.2f} {OUT['label_PERM_minus_BAL']['ci']}",
     "by operator   S: " + "  ".join(f"{op} {OUT['S_' + op]['value']:+.1f} {OUT['S_' + op]['ci']}" for op in ("row", "col", "con", "sgn")),
     "by operator   G: " + "  ".join(f"{op} {OUT['G_' + op]['value']:+.1f} {OUT['G_' + op]['ci']}" for op in ("row", "col", "con", "sgn")),
     f"rank correlation of predicted and observed steering over {OUT['map_prediction']['types']} types: {OUT['map_prediction']['spearman_types_S']}"]
open(H + "out/g_dir_report.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
