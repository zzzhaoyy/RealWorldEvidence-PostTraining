#!/usr/bin/env python3
"""Report of the replication on swapped entities, exactly as pre-registered in out/l_swap_prereg.json. Computed only when all 15 evaluations exist.
Test: suite_gpool.json, questions about the 93 former training entities (here never trained on).
  macro     forced choice between the two directions (chance 50) on directional questions, mean over question types with at least 25 of them
  nll, acc3 -log p(verified answer) and accuracy over the three options, position-free, all questions, mean over the same types
  pooled    forced choice, every directional question counted once
PRIMARY    E - H on macro: two-sided bootstrap p < 0.05 and a positive value (one comparison, no correction)
SECONDARY  E - C, C - H; by operator; by kind of unseen entity; pooled; nll; acc3; inverse-variance mean with the first estimate (P3 of k_peg_report_core.json)
Intervals: 2,000 draws, entity clusters (question weight = product of the multiplicities of its distinct clusters) and seeds as paired blocks."""
import json, os, sys, collections, warnings, numpy as np
from scipy import sparse
H = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, H); import k20_peg_core as K, l20_swap_run as R
TEST = "--test" in sys.argv                                     # self-test on finished evaluations of OTHER models (no l_* file is read)
NAME = (lambda a, s: f"g_ANTI_s{s % 2}_r{1 + 'HEC'.index(a) % 3}_pool") if TEST else (lambda a, s: f"l_{a}_s{s}")
miss = [NAME(a, s) for a in R.ARMS for s in R.SEEDS if not os.path.exists(H + f"out/{NAME(a, s)}.json")]
if miss: print(f"incomplete: {len(miss)} of 15 evaluations missing, nothing is reported", miss[:5]); sys.exit(1)
S = json.load(open(H + "suite_gpool.json")); OFF = {x["id"]: i for i, x in enumerate(S)}; N = len(S); ty = np.array([x["meta"]["type"] for x in S]); gold = np.array([x["gold"] for x in S]); dirq = gold != 2
ENT = [[e for e in x["id"].split("|") if e in K.T2] for x in S]; assert all(1 <= len(e) <= 2 and all(K.T2[q]["split"] == "train" for q in e) for e in ENT); kd = np.array([K.T2[e[0]]["kind"] for e in ENT]); op = np.array([t.split("|")[0] for t in ty])
cl = [sorted({K.CL[q] for q in e}) for e in ENT]; nm = sorted({c for c_ in cl for c in c_}); ix = {c: i for i, c in enumerate(nm)}; c1 = np.array([ix[c[0]] for c in cl]); c2 = np.array([ix[c[1]] if len(c) == 2 else -1 for c in cl])
def load(n):
    d = json.load(open(H + f"out/{n}.json")); o = np.full((N, 3), np.nan)
    for i, s in zip(d["ids"], d["s0"]): v = (np.array(s[:3]) + np.array(d["s1"][i][:3])) / 2; o[OFF[i]] = v - np.logaddexp.reduce(v)
    return o
def three(v): return (v[:, :2].argmax(1) == gold) * 1., -v[np.arange(N), gold], (v.argmax(1) == gold) * 1.
COLS = [(a, s) for a in R.ARMS for s in R.SEEDS]; raw = [three(load(NAME(a, s))) for a, s in COLS]; NB = None
FC, NL, A3 = (np.array([r[k] for r in raw]).T for k in range(3)); full = [k for k in range(N) if np.isfinite(NL[k]).all()]
if not TEST: assert len(full) == N
types = [t for t in sorted(set(ty)) if (dirq & (ty == t)).sum() >= 25]
def rows_(G): I, J = zip(*[(g, j) for g, m in enumerate(G) for j in np.where(m)[0]]); return sparse.csr_matrix((np.ones(len(I)), (I, J)), shape=(len(G), N))
by = lambda extra, least: [dirq & (ty == t) & extra for t in types if (dirq & (ty == t) & extra).sum() >= least]; al = np.ones(N, bool); fin = np.zeros(N, bool); fin[full] = True
M = dict(macro=rows_(by(fin, 25)), pooled=rows_([dirq & fin])); NMO = {"row": "one entity, two targets", "col": "two entities", "con": "effect modification", "sgn": "single effect"}
for o in NMO: M[NMO[o]] = rows_(by((op == o) & fin, 20))
for k, c in (("disease", "cond"), ("drug", "drug"), ("gene", "gene")): M[k] = rows_(by((kd == c) & fin, 20))
ALLT = rows_([(ty == t) & fin for t in types]); cols = {a: [i for i, c in enumerate(COLS) if c[0] == a] for a in R.ARMS}; n5 = len(R.SEEDS)
def stats(w, sd):
    o = {}
    for k, m in list(M.items()) + [("nll", ALLT), ("acc3", ALLT)]:
        f = NL if k == "nll" else A3 if k == "acc3" else FC; den = m @ w; ok = den > 0; v = (1 if k == "nll" else 100) * (np.asarray(m @ (w[:, None] * np.nan_to_num(f)))[ok] / den[ok][:, None]).mean(0); y = {a: v[[cols[a][i] for i in sd]].mean() for a in R.ARMS}
        for a, q in y.items(): o[(k, a)] = q
        for a, b in (("E", "H"), ("E", "C"), ("C", "H")): o[(k, f"{a} - {b}")] = y[a] - y[b]
    return o
if __name__ == "__main__":
    np.seterr(invalid="ignore", divide="ignore"); rng = np.random.default_rng(0); pt = stats(np.ones(N), list(range(n5))); D = collections.defaultdict(list)
    for _ in range(50 if TEST else 2000):
        b = np.bincount(rng.integers(0, len(nm), len(nm)), minlength=len(nm)).astype(float)
        for k, q in stats(b[c1] * np.where(c2 >= 0, b[np.maximum(c2, 0)], 1.0), list(rng.integers(0, n5, n5))).items(): D[k].append(q)
    OUT = collections.defaultdict(dict)
    for (k, a), q in pt.items(): z = np.array(D[(k, a)]); z = z[np.isfinite(z)]; OUT[k][a] = dict(value=round(float(q), 3), ci=[round(float(x), 3) for x in np.percentile(z, [2.5, 97.5])], p=round(float(max(min(1., 2 * min((z <= 0).mean(), (z >= 0).mean())), 1 / len(z))), 4), se=round(float(z.std()), 3))
    P = dict(OUT["macro"]["E - H"]); P["supported"] = bool(P["p"] < .05 and P["value"] > 0); pd = stats(np.ones(N), [0]); seeds = {a: {str(s): round(float(stats(np.ones(N), [j])[("macro", a)]), 2) for j, s in enumerate(R.SEEDS)} for a in R.ARMS}
    res = dict(primary=P, measures=OUT, per_seed_macro=seeds, size=dict(questions=int((dirq & fin).sum()), all_questions=int(fin.sum()), types=len(types), clusters=len(nm), entities=len({q for e in ENT for q in e})))
    if not TEST:
        f = json.load(open(H + "out/k_peg_report_core.json"))["measures"]["macro"]["what to learn"]; s1 = (f["ci"][1] - f["ci"][0]) / 3.92; w1, w2 = 1 / s1 ** 2, 1 / P["se"] ** 2; m = (w1 * f["value"] + w2 * P["value"]) / (w1 + w2); se = (w1 + w2) ** -.5
        res["both experiments, inverse variance (secondary)"] = dict(first=f, value=round(m, 3), ci=[round(m - 1.96 * se, 3), round(m + 1.96 * se, 3)])
        d = json.load(open(H + "out/g_pool_base.json")); res["untrained"] = None
        if "s0" in d and len(d["ids"]) == N: u = three(load("g_pool_base"))[0]; res["untrained"] = dict(macro=round(100 * float(np.mean([u[dirq & (ty == t)].mean() for t in types])), 2))
    print("\n".join([f"size {res['size']}", f"PRIMARY E - H, macro: {P}", f"per seed {seeds}"] + [f"{k}: {res[k]}" for k in res if k.startswith(("both", "untr"))] + [f"{k}: " + " | ".join(f"{a} {e['value']} {e['ci']}" for a, e in v.items()) for k, v in OUT.items()]))
    if not TEST: json.dump(res, open(H + "out/l_swap_report.json", "w"), indent=1)
