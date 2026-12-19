#!/usr/bin/env python3
"""Report of extrapolation scaling, exactly as pre-registered in out/h_entity_prereg.json (written before any gv_* evaluation and before any gw_* run existed).
Computed only when every evaluation of both grids exists. Questions: the directional questions of suite_gconf (validation entities) and suite_gtest (test entities)
pooled; no entity asked about occurs in the training pool. Score: forced choice, mean over question types with at least 20 pooled questions.
  ALL  every kind     disease / drug / gene  by the kind of the unseen entity
PRIMARY 1  E2 - E8 on ALL (four times the training entities, with all their questions)      PRIMARY 2  M4 - E4 on ALL (same number of questions of every type, all entities
against a quarter of them)      Holm over the two, supported with adjusted p < 0.05 and a positive value.
Secondary: the same per kind; every E, M and V arm per kind; V14439 - V900, V14439 - V3600 and the slope per doubling of answers per kind; M8 - E8, M2 - E2; V14439 - P14439.
Intervals: 2,000 draws, entity clusters of both sets (question weight = product of the multiplicities of its distinct clusters) and seeds as blocks inside a grid."""
import json, os, sys, collections, importlib.util, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"
def imp(n, f): sp = importlib.util.spec_from_file_location(n, H + f); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
v, w_ = imp("h10", "h10_scale_run.py"), imp("h20", "h20_entity_run.py"); RUN = {**{("gv", a): s for a, s in v.SEEDS.items()}, **{("gw", a): s for a, s in w_.SEEDS.items()}}
miss = [f"{g}_{a}_s{s}_{u}" for (g, a), S in RUN.items() for s in S for u in ("conf", "dev") if not os.path.exists(H + f"out/{g}_{a}_s{s}_{u}.json")]
if miss: print(f"incomplete: {len(miss)} evaluations missing, nothing is reported", miss[:5]); sys.exit(1)
Q, ty, kd, cl, gold = [], [], [], [], []; OFF = {}
for u, f in (("conf", "suite_gconf.json"), ("dev", "suite_gtest.json")):
    S = json.load(open(H + f)); OFF[u] = {x["id"]: len(Q) + i for i, x in enumerate(S)}
    for x in S:
        m = x["meta"]; e = w_.ents(x["id"], m["type"]); assert len(e) == (2 if m["type"].startswith("col|") else 1) and all(w_.T2[q]["split"] != "train" and q not in w_.TRN for q in e) and len({w_.kind[q] for q in e}) == 1, x["id"]; Q.append(x); ty.append(m["type"]); kd.append(w_.kind[e[0]]); gold.append(x["gold"])
        cl.append([f"{u}|{c}" for c in dict.fromkeys(map(str, m["clusters"] if "clusters" in m else [m["cluster"]] + ([m["cluster_b"]] if "cluster_b" in m else [])))])
N = len(Q); ty, kd, gold = map(np.array, (ty, kd, gold)); nm = sorted({c for c_ in cl for c in c_}); ix = {c: i for i, c in enumerate(nm)}; c1 = np.array([ix[c[0]] for c in cl]); c2 = np.array([ix[c[1]] if len(c) == 2 else -1 for c in cl]); assert max(map(len, cl)) <= 2
def load(names):
    o = np.full(N, -1.0)
    for u, n in names.items():
        d = json.load(open(H + f"out/{n}.json"))
        for i, s in zip(d["ids"], d["s0"]): j = OFF[u][i]; o[j] = int((np.array(s[:3]) + np.array(d["s1"][i][:3]))[:2].argmax()) == gold[j]
    assert (o >= 0).all(), names; return o
F = {(g, a, s): load({u: f"{g}_{a}_s{s}_{u}" for u in ("conf", "dev")}) for (g, a), S in RUN.items() for s in S}; F["untrained"] = load(dict(conf="gr_BASE_test", dev="g_test_base"))
def opts(x): L = x["messages"][1]["content"].split("\n\nOptions:\n", 1)[1].split("\n\n")[0].split("\n"); return [L[0][3:], L[1][3:]]
win = collections.defaultdict(collections.Counter)
for x in w_.POOL:
    if x["gold"] != 2: o = opts(x); win[(x["meta"]["type"], tuple(sorted(o)))][o[x["gold"]]] += 1
def blind(x): o = opts(x); c = win[(x["meta"]["type"], tuple(sorted(o)))]; return .5 if x["gold"] == 2 or c[o[0]] == c[o[1]] else float((0 if c[o[0]] > c[o[1]] else 1) == x["gold"])
F["rule"] = np.array([blind(x) for x in Q]); KIND = dict(ALL=None, disease="cond", drug="drug", gene="gene"); MS = {}
for k, c in KIND.items(): b = (gold != 2) & (np.ones(N, bool) if c is None else kd == c); MS[k] = [b & (ty == t) for t in sorted(set(ty)) if (b & (ty == t)).sum() >= 20]
V = [f"V{n}" for n in v.SIZES]; LG = np.log2(v.SIZES)
def stats(w, sv, sp, sw):
    o = {}
    for k, ms in MS.items():
        sc = lambda f: 100 * float(np.nanmean([(w[m] * f[m]).sum() / w[m].sum() if w[m].sum() > 0 else np.nan for m in ms])); y = {a: np.mean([sc(F[("gv", a, s)]) for s in sv]) for a in V}; y["P14439"] = np.mean([sc(F[("gv", "P14439", s)]) for s in sp])
        for a in w_.SEEDS: y[a] = np.mean([sc(F[("gw", a, s)]) for s in sw])
        y["untrained"], y["entity-blind rule"] = sc(F["untrained"]), sc(F["rule"])
        for a, q in y.items(): o[(k, a)] = q
        for a, b in (("E2", "E8"), ("E4", "E8"), ("E2", "E4"), ("M8", "E8"), ("M4", "E4"), ("M2", "E2"), ("V14439", "E2"), ("V14439", "V900"), ("V14439", "V3600"), ("V14439", "P14439"), ("V14439", "untrained"), ("V14439", "entity-blind rule")): o[(k, f"{a} - {b}")] = y[a] - y[b]
        o[(k, "slope per doubling of answers")] = float(((LG - LG.mean()) * np.array([y[a] for a in V])).sum() / ((LG - LG.mean()) ** 2).sum())
    return o
SV, SP, SW = (list(x) for x in (v.SEEDS["V900"], v.SEEDS["P14439"], w_.SEEDS["E4"])); rng = np.random.default_rng(0); pk = lambda S: [S[i] for i in rng.integers(0, len(S), len(S))]; pt = stats(np.ones(N), SV, SP, SW); D = collections.defaultdict(list)
for _ in range(2000):
    b = np.bincount(rng.integers(0, len(nm), len(nm)), minlength=len(nm)).astype(float)
    for k, q in stats(b[c1] * np.where(c2 >= 0, b[np.maximum(c2, 0)], 1.0), pk(SV), pk(SP), pk(SW)).items(): D[k].append(q)
R = {k: {} for k in KIND}
for (k, a), q in pt.items(): z = np.array(D[(k, a)]); z = z[~np.isnan(z)]; R[k][a] = dict(valid_draws=len(z), value=round(q, 2), ci=[round(float(x), 2) for x in np.percentile(z, [2.5, 97.5])], p=round(float(max(min(1., 2 * min((z <= 0).mean(), (z >= 0).mean())), 1 / len(z))), 4))
P = {a: dict(R["ALL"][a]) for a in ("E2 - E8", "M4 - E4")}; run = 0.
for j, (a, e) in enumerate(sorted(P.items(), key=lambda t: t[1]["p"])): run = max(run, min(1., (2 - j) * e["p"])); e["p_holm"] = round(run, 4); e["supported"] = bool(run < .05 and e["value"] > 0)
R["primary"] = P; R["size"] = {k: dict(questions=int(sum(m.sum() for m in ms)), types=len(ms), unseen_entities=len({e for i in np.where(np.any(ms, 0))[0] for e in w_.ents(Q[i]["id"], ty[i])})) for k, ms in MS.items()}
L = [f"sizes {R['size']}"] + [f"PRIMARY {a}: {e}" for a, e in P.items()] + [f"{k}: " + " | ".join(f"{a} {e['value']} {e['ci']}" for a, e in R[k].items()) for k in KIND]
print("\n".join(L)); json.dump(R, open(H + "out/h_entity_report.json", "w"), indent=1); open(H + "out/h_entity_report.txt", "w").write("\n".join(L) + "\n")
