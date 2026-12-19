#!/usr/bin/env python3
"""Report of the PEG experiment, exactly as pre-registered in out/k_peg_prereg.json (written before any k_* or kp_* file existed). Computed only when every evaluation
of the 3,600-question runs exists; the full-size pair (FPOOL, FPEG) is added once its 12 evaluations exist too (--core writes the first report under another name).
Questions: suite_gconf (validation entities) and suite_gtest (test entities) pooled; no entity asked about occurs in training.
  macro     forced choice between the two directions (chance 50) on directional questions, mean over question types with at least 25 pooled questions
  weak      the same accuracy, mean over the WEAK patterns = the highest quarter of the perplexity u(z) averaged over the five probe seeds, among patterns with at least 8
            pooled directional test questions; u(z) is read on training entities only. other = the remaining patterns.
  nll, acc3 -log p(verified answer) over the three options and three-option accuracy, position-free, all questions, mean over the same types
PRIMARY (two-sided bootstrap, Holm over three, supported with adjusted p < 0.05 and a positive value)
  P1 the whole algorithm   PEGe - POOLh on macro
  P2 where to write        mean of PEGh - GENh and PEGe - GENe on weak
  P3 what to learn         mean of GENe - GENh and PEGe - PEGh on macro
Intervals: 2,000 draws, entity clusters (question weight = product of the multiplicities of its distinct clusters) and seeds as paired blocks (arms of one seed stay together)."""
import json, os, sys, collections, importlib.util, warnings, numpy as np
from scipy import sparse
H = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, H); import k20_peg_core as K, k30_peg_run as R
sp = importlib.util.spec_from_file_location("h20", H + "h20_entity_run.py"); w_ = importlib.util.module_from_spec(sp); sp.loader.exec_module(w_)
CORE = "--core" in sys.argv; ARMS = {a: v for a, v in R.ARMS.items() if not (CORE and a[0] == "F")}; RUN = [(a, s) for a, (_, _, S) in ARMS.items() for s in S]; miss = [f"k_{a}_s{s}_{u}" for a, s in RUN for u in ("conf", "dev") if not os.path.exists(H + f"out/k_{a}_s{s}_{u}.json")]
if miss: print(f"incomplete: {len(miss)} of {2 * len(RUN)} evaluations missing, nothing is reported", miss[:5]); sys.exit(1)
Q, ty, kd, cl, gold, lab = [], [], [], [], [], []; OFF = {}
def opts(x): L = x["messages"][1]["content"].split("\n\nOptions:\n", 1)[1].split("\n\n")[0].split("\n"); return [L[0][3:], L[1][3:]]
for u, f in (("conf", "suite_gconf.json"), ("dev", "suite_gtest.json")):
    S = json.load(open(H + f)); OFF[u] = {x["id"]: len(Q) + i for i, x in enumerate(S)}
    for x in S:
        m = x["meta"]; t = m["type"]; e = w_.ents(x["id"], t); assert all(K.T2[q]["split"] != "train" for q in e) and len({w_.kind[q] for q in e}) == 1, x["id"]; tk = x["id"].split("|"); i = [k for k, z in enumerate(tk) if z in w_.FAM][-1]
        op = t.split("|")[0]; lab.append([(t, z) for z in (tk[i + 1:i + 3] if op == "row" else [m["mod"]] if op == "con" else [tk[i + 1]])]); Q.append(x); ty.append(t); kd.append(w_.kind[e[0]]); gold.append(x["gold"])
        cl.append([f"{u}|{c}" for c in dict.fromkeys(map(str, m["clusters"] if "clusters" in m else [m["cluster"]] + ([m["cluster_b"]] if "cluster_b" in m else [])))])
N = len(Q); ty, kd, gold = map(np.array, (ty, kd, gold)); nm = sorted({c for c_ in cl for c in c_}); ix = {c: i for i, c in enumerate(nm)}; c1 = np.array([ix[c[0]] for c in cl]); c2 = np.array([ix[c[1]] if len(c) == 2 else -1 for c in cl]); assert max(map(len, cl)) <= 2
def load(names):
    fc = np.full(N, np.nan); nll = np.full(N, np.nan); a3 = np.full(N, np.nan)
    for u, n in names.items():
        d = json.load(open(H + f"out/{n}.json"))
        for i, s in zip(d["ids"], d["s0"]):
            j = OFF[u][i]; v = (np.array(s[:3]) + np.array(d["s1"][i][:3])) / 2; v = v - np.logaddexp.reduce(v); fc[j] = int(v[:2].argmax()) == gold[j]; nll[j] = -v[gold[j]]; a3[j] = int(v.argmax()) == gold[j]
    assert np.isfinite(fc).all() and np.isfinite(nll).all(), names; return fc, nll, a3
COLS = RUN + [("untrained", 0)]; raw = [load({u: f"k_{a}_s{s}_{u}" for u in ("conf", "dev")}) if a != "untrained" else load(dict(conf="gr_BASE_test", dev="g_test_base")) for a, s in COLS]; FC, NL, A3 = (np.array([r[k] for r in raw]).T for k in range(3))
U = K.universe(); Z = K.patterns(U); us = [R.perplexity(U, s, Z)[0] for s in R.S5]; u = {z: float(np.mean([v[z] for v in us])) for z in Z}; dirq = gold != 2; nz = collections.Counter(z for j in np.where(dirq)[0] for z in set(lab[j]))
elig = sorted((z for z in Z if nz[z] >= 8), key=lambda z: -u[z]); weak = elig[:round(len(elig) / 4)]; other = elig[len(weak):]; types = [t for t in sorted(set(ty)) if (dirq & (ty == t)).sum() >= 25]
def rows_(groups, member): I, J = zip(*[(g, j) for g, z in enumerate(groups) for j in member(z)]); return sparse.csr_matrix((np.ones(len(I)), (I, J)), shape=(len(groups), N))
byp = collections.defaultdict(list)
for j in np.where(dirq)[0]:
    for z in set(lab[j]): byp[z].append(j)
M = dict(macro=rows_(types, lambda t: np.where(dirq & (ty == t))[0]), weak=rows_(weak, byp.get), other=rows_(other, byp.get))
for k, c in (("disease", "cond"), ("drug", "drug"), ("gene", "gene")): T_ = [t for t in types if (dirq & (ty == t) & (kd == c)).sum() >= 20]; M[k] = rows_(T_, lambda t: np.where(dirq & (ty == t) & (kd == c))[0])
ALLT = rows_(types, lambda t: np.where(ty == t)[0])
def scores(w):
    """-> {measure: value per column of COLS}"""
    o = {}
    for k, m in list(M.items()) + [("nll", ALLT), ("acc3", ALLT)]:
        f = NL if k == "nll" else A3 if k == "acc3" else FC; den = m @ w; ok = den > 0; o[k] = (1 if k == "nll" else 100) * (np.asarray(m @ (w[:, None] * f))[ok] / den[ok][:, None]).mean(0)
    return o
col = {c: i for i, c in enumerate(COLS)}
PAIRS = [("PEGe", "POOLh"), ("GENh", "POOLh"), ("PEGh", "GENh"), ("PEGe", "GENe"), ("GENe", "GENh"), ("PEGe", "PEGh")] + ([] if CORE else [("FPEG", "FPOOL")])
def stats(w, s5, s3, s2):
    sc = scores(w); o = {}
    for k, v in sc.items():
        S = {a: {5: s5, 3: s3, 2: s2}[len(v_[2])] for a, v_ in ARMS.items()}; y = {a: np.mean([v[col[(a, s)]] for s in S[a]]) for a in S}; y["untrained"] = v[col[("untrained", 0)]]
        for a, q in y.items(): o[(k, a)] = q
        for a, b in PAIRS: o[(k, f"{a} - {b}")] = y[a] - y[b]
        o[(k, "PEGe - PERM")] = np.mean([v[col[("PEGe", s)]] - v[col[("PERM", s)]] for s in s2]); o[(k, "PEGe - untrained")] = y["PEGe"] - y["untrained"]
        o[(k, "where to write")] = ((y["PEGh"] - y["GENh"]) + (y["PEGe"] - y["GENe"])) / 2; o[(k, "what to learn")] = ((y["GENe"] - y["GENh"]) + (y["PEGe"] - y["PEGh"])) / 2
    return o
if __name__ == "__main__":
    TAG = "_core" if CORE else ""; np.seterr(invalid="ignore", divide="ignore"); warnings.filterwarnings("ignore", "Mean of empty slice")
    rng = np.random.default_rng(0); pk = lambda S: [S[i] for i in rng.integers(0, len(S), len(S))]; pt = stats(np.ones(N), R.S5, R.S5[:3], R.S5[:2]); D = collections.defaultdict(list)
    for _ in range(2000):
        b = np.bincount(rng.integers(0, len(nm), len(nm)), minlength=len(nm)).astype(float)
        for k, q in stats(b[c1] * np.where(c2 >= 0, b[np.maximum(c2, 0)], 1.0), pk(R.S5), pk(R.S5[:3]), pk(R.S5[:2])).items(): D[k].append(q)
    OUT = collections.defaultdict(dict)
    for (k, a), q in pt.items(): z = np.array(D[(k, a)]); z = z[np.isfinite(z)]; OUT[k][a] = dict(value=round(float(q), 3), ci=[round(float(x), 3) for x in np.percentile(z, [2.5, 97.5])], p=round(float(max(min(1., 2 * min((z <= 0).mean(), (z >= 0).mean())), 1 / len(z))), 4))
    P = {"P1 whole algorithm, macro": OUT["macro"]["PEGe - POOLh"], "P2 where to write, weak patterns": OUT["weak"]["where to write"], "P3 what to learn, macro": OUT["macro"]["what to learn"]}; P = {k: dict(v) for k, v in P.items()}; run = 0.
    for j, (a, e) in enumerate(sorted(P.items(), key=lambda t: t[1]["p"])): run = max(run, min(1., (3 - j) * e["p"])); e["p_holm"] = round(run, 4); e["supported"] = bool(run < .05 and e["value"] > 0)
    seeds = {a: {str(s): {k: round(float(v[col[(a, s)]]), 2) for k, v in scores(np.ones(N)).items()} for s in S} for a, (_, _, S) in ARMS.items()}
    res = dict(primary=P, measures=OUT, per_seed=seeds, size=dict(questions=int(dirq.sum()), types=len(types), patterns=len(elig), weak=len(weak)), weak_patterns=[[*z, round(u[z], 3), nz[z]] for z in weak])
    L = [f"size {res['size']}"] + [f"PRIMARY {a}: {e}" for a, e in P.items()] + [f"{k}: " + " | ".join(f"{a} {e['value']} {e['ci']}" for a, e in v.items()) for k, v in OUT.items()]; print("\n".join(L)); json.dump(res, open(H + f"out/k_peg_report{TAG}.json", "w"), indent=1); open(H + f"out/k_peg_report{TAG}.txt", "w").write("\n".join(L) + "\n")
