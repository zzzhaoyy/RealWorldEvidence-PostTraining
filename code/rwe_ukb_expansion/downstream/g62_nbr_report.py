#!/usr/bin/env python3
"""Report of the comorbid-neighbour training experiment, exactly as pre-registered in out/g_nbr_prereg.json (written before any gn_* run existed).
Nothing is computed until all 21 evaluations exist. Score: forced choice between the two directions (both option orders added) on directional questions of the
confirmatory test, per question type; 'macro' = mean over the scored types with at least 10 such questions inside the mask in use.
Mask of (split, half): validation questions whose entities are all conditions of that half (g60_nbr_run.half) that have neighbours.
PRIMARY   S = mean over the 6 (split, half) of macro[ NEAR(split, half) - NEAR(split, other half) ] on the questions of (split, half)
          (evidence about the diseases comorbid with the asked diseases, against the same amount of evidence about diseases comorbid with other diseases)
Secondary: own - BAL and other - BAL on the same questions | S by operator (development map: col and sgn positive, row zero) | NEAR - BAL on all questions.
Intervals: 2,000 draws; validation clusters resampled (question weight = product of the multiplicities of its distinct clusters) and the three training seeds
resampled within each arm in the same draw. Two-sided bootstrap p. Aggregates only. Usage: python g62_nbr_report.py"""
import json, os, sys, collections, importlib.util, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"
spec = importlib.util.spec_from_file_location("g60", H + "g60_nbr_run.py"); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
SEEDS, SPLITS, HS, O = g.SEEDS, g.SPLITS, ("A", "B"), {"A": "B", "B": "A"}; ARMS = ["BAL"] + [f"NEAR{j}{h}" for j in SPLITS for h in HS]
missing = [f"gn_{a}_s{s}" for a in ARMS for s in SEEDS if not os.path.exists(H + f"out/gn_{a}_s{s}_test.json")]
if missing: print(f"grid incomplete: {len(missing)} of {len(ARMS) * len(SEEDS)} evaluations missing, nothing is reported", missing[:6]); sys.exit(1)
C = json.load(open(H + "suite_gconf.json")); ST = json.load(open(H + "out/g_conf_types.json"))["scored_types"]; ID = {x["id"]: i for i, x in enumerate(C)}; N = len(C)
gold = np.array([x["gold"] for x in C]); typ = np.array([ST.index(x["meta"]["type"]) if x["meta"]["type"] in ST else -1 for x in C]); dirm = (gold != 2) & (typ >= 0)
EN = [g.ents(x["id"], x["meta"]["type"]) for x in C]; assert all(e in g.T2 and g.T2[e]["split"] == "val" for es in EN for e in es)
CL = [x["meta"]["clusters"] for x in C]; names = sorted({c for cs in CL for c in cs}); cx = {c: i for i, c in enumerate(names)}; NC = len(names)
c1 = np.array([cx[cs[0]] for cs in CL]); c2 = np.array([cx[cs[1]] if len(cs) == 2 else -1 for cs in CL])
def load(name):
    d = json.load(open(H + f"out/{name}.json")); fc = np.zeros(N); seen = np.zeros(N, bool)
    for id_, s0 in zip(d["ids"], d["s0"]):
        i = ID[id_]; v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); fc[i] = float(int(v[:2].argmax()) == gold[i]); seen[i] = True
    assert seen.all(), name; return fc
R = np.stack([load(f"gn_{a}_s{s}_test") for a in ARMS for s in SEEDS]); RI = {(a, k): i * len(SEEDS) + k for i, a in enumerate(ARMS) for k in range(len(SEEDS))}
VS = set(g.VCN); MASKS = {"all": dirm}
for j in SPLITS:
    for h in HS: MASKS[(j, h)] = dirm & np.array([all(e in VS and g.half(e, j) == h for e in EN[i]) for i in range(N)])
TMk = {m: np.stack([(typ == k) & v for k in range(len(ST))]).astype(float) for m, v in MASKS.items()}; OKT = {m: TMk[m].sum(1) >= 10 for m in MASKS}
def tmeans(w):
    out = {}
    for m in MASKS: A = TMk[m] * w; den = A.sum(1, keepdims=True); out[m] = 100 * (A @ R.T) / np.maximum(den, 1e-12); out[m][den[:, 0] <= 0] = np.nan
    return out
def arm(tm, m, a, pick): return np.mean([tm[m][:, RI[(a, k)]] for k in pick[a]], 0)
def mac(v, m, op=None):
    ok = OKT[m] & ~np.isnan(v) & (np.array([t.startswith(op) for t in ST]) if op else True); return float(v[ok].mean()) if ok.any() else np.nan
def stats(w, pick):
    tm = tmeans(w); o = {}; S, G, CO = [], [], []; byop = collections.defaultdict(list)
    for j in SPLITS:
        for h in HS:
            m = (j, h); own, oth, bal = arm(tm, m, f"NEAR{j}{h}", pick), arm(tm, m, f"NEAR{j}{O[h]}", pick), arm(tm, m, "BAL", pick)
            S.append(mac(own - oth, m)); G.append(mac(own - bal, m)); CO.append(mac(oth - bal, m))
            for op in ("row", "col", "con", "sgn"): byop[op].append(mac(own - oth, m, op))
    o["S"], o["own_minus_BAL"], o["other_minus_BAL"] = float(np.nanmean(S)), float(np.nanmean(G)), float(np.nanmean(CO))
    bal = arm(tm, "all", "BAL", pick); o["BAL"] = mac(bal, "all"); o["NEAR_all_minus_BAL"] = float(np.mean([mac(arm(tm, "all", f"NEAR{j}{h}", pick) - bal, "all") for j in SPLITS for h in HS]))
    for op in ("row", "col", "con", "sgn"): o[f"S_{op}"] = float(np.nanmean(byop[op])) if not np.all(np.isnan(byop[op])) else np.nan
    return o
ONE = np.ones(N); FULL = {a: list(range(len(SEEDS))) for a in ARMS}; point = stats(ONE, FULL); rng = np.random.default_rng(0); B = collections.defaultdict(list)
for _ in range(2000):
    b = np.bincount(rng.integers(0, NC, NC), minlength=NC).astype(float); w = b[c1] * np.where(c2 >= 0, b[np.maximum(c2, 0)], 1.0)
    for k, v in stats(w, {a: list(rng.integers(0, len(SEEDS), len(SEEDS))) for a in ARMS}).items(): B[k].append(v)
def summ(k):
    v = np.array(B[k]); v = v[~np.isnan(v)]
    if not len(v) or point[k] != point[k]: return dict(value=None, ci=None, p=None)
    p = 2 * min((v <= 0).mean(), (v >= 0).mean()); return dict(value=round(point[k], 2), ci=[round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)], p=round(float(min(1.0, max(p, 1 / len(v)))), 4))
OUT = {k: summ(k) for k in point}; OUT["S"]["supported"] = bool(OUT["S"]["p"] < 0.05 and OUT["S"]["value"] > 0)
OUT["questions"] = {str(m): int(v.sum()) for m, v in MASKS.items()}; OUT["types_scored_per_mask"] = {str(m): int(v.sum()) for m, v in OKT.items()}
json.dump(OUT, open(H + "out/g_nbr_report.json", "w"), indent=1); f = lambda k: f"{OUT[k]['value']:+.2f} {OUT[k]['ci']}" if OUT[k]["value"] is not None else "n/a"
L = [f"Comorbid-neighbour training, 600 answers, {len(SEEDS)} seeds per arm; questions per (split, half): {OUT['questions']}",
     f"PRIMARY own neighbours - other neighbours, on own questions: {f('S')}  p {OUT['S']['p']}  supported {OUT['S']['supported']}",
     f"own neighbours - BAL: {f('own_minus_BAL')} | other neighbours - BAL: {f('other_minus_BAL')} | NEAR - BAL on all questions: {f('NEAR_all_minus_BAL')} (BAL {OUT['BAL']['value']})",
     "by operator: " + "  ".join(f"{op} {f('S_' + op)}" for op in ("row", "col", "con", "sgn"))]
open(H + "out/g_nbr_report.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
