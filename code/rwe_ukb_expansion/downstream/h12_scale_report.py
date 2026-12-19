#!/usr/bin/env python3
"""Report of the scaling experiment, exactly as pre-registered in out/h_scale_prereg.json (written before any gv_* run existed). Nothing is computed until every evaluation exists.
Score: forced choice between the two directions (both option orders added) on directional questions, MACRO = mean over question types.
  conf  confirmatory test, validation entities, the scored types of out/g_conf_types.json (primary)      dev  development test, test entities, all types (secondary)
PRIMARY 1  V14439 - V900 on conf      PRIMARY 2  V14439 - V3600 on conf      (Holm over the two; supported with adjusted p < 0.05 and a positive value)
Secondary  every doubling; slope per doubling (least squares on log2 of the number of answers) below and above 1,800 answers and their difference; two-entity
questions (an entity-blind rule scores 50), one-entity questions and the other forms apart; the permuted control; the entity-blind rule of the whole pool; the dev test.
Intervals: 2,000 draws, entity clusters (question weight = product of the multiplicities of its distinct clusters) and training seeds resampled, the seeds as blocks
because the subsets of a seed are nested (the control has its own seeds). Two-sided bootstrap p. Aggregates only. Usage: python h12_scale_report.py"""
import json, os, sys, collections, importlib.util, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"
sp = importlib.util.spec_from_file_location("h10", H + "h10_scale_run.py"); h = importlib.util.module_from_spec(sp); sp.loader.exec_module(h)
ARMS = [f"V{n}" for n in h.SIZES]; SD = list(h.SEEDS[ARMS[0]]); SP = list(h.SEEDS["P14439"]); NAMES = [(a, s, u) for a in h.SEEDS for s in h.SEEDS[a] for u in ("conf", "dev")]; assert all(list(h.SEEDS[a]) == SD for a in ARMS)
missing = [f"gv_{a}_s{s}_{u}" for a, s, u in NAMES if not os.path.exists(H + f"out/gv_{a}_s{s}_{u}.json")]
if missing: print(f"grid incomplete: {len(missing)} of {len(NAMES)} evaluations missing, nothing is reported", missing[:6]); sys.exit(1)
def opts(x): L = x["messages"][1]["content"].split("\n\nOptions:\n", 1)[1].split("\n\n")[0].split("\n"); return [L[0][3:], L[1][3:]]
win = collections.defaultdict(collections.Counter)
for x in h.POOL:
    if x["gold"] != 2: o = opts(x); win[(x["meta"]["type"], tuple(sorted(o)))][o[x["gold"]]] += 1
FORMS = {"two entities": ("col",), "one entity, two targets": ("row",), "effect modification": ("con",), "single effect": ("sgn",)}; LG = np.log2(h.SIZES); LO = [0, 1, 2]; HI = [2, 3, 4, 5]
slope = lambda y, k: float(np.polyfit(LG[k], np.asarray(y)[k], 1)[0])
class Suite:
    def __init__(z, u, file, types, base):
        z.S = json.load(open(H + file)); z.N = len(z.S); z.ID = {x["id"]: i for i, x in enumerate(z.S)}; z.gold = np.array([x["gold"] for x in z.S]); z.types = types
        t = np.array([types.index(x["meta"]["type"]) if x["meta"]["type"] in types else -1 for x in z.S]); z.TM = [(t == k) & (z.gold != 2) for k in range(len(types))]; assert all(m.any() for m in z.TM)
        cl = [list(dict.fromkeys(str(c) for c in (x["meta"]["clusters"] if "clusters" in x["meta"] else [x["meta"]["cluster"]] + ([x["meta"]["cluster_b"]] if "cluster_b" in x["meta"] else [])))) for x in z.S]
        nm = sorted({c for c_ in cl for c in c_}); ix = {c: i for i, c in enumerate(nm)}; z.NC = len(nm); assert max(map(len, cl)) <= 2; z.c1 = np.array([ix[c[0]] for c in cl]); z.c2 = np.array([ix[c[1]] if len(c) == 2 else -1 for c in cl])
        z.F = {(a, s): z.load(f"gv_{a}_s{s}_{u}") for a in h.SEEDS for s in h.SEEDS[a]}; z.base = z.load(base); z.rule = np.array([z.blind(x) for x in z.S])
        z.K = {"MACRO": list(range(len(types))), **{f: [k for k, ty in enumerate(types) if ty.split("|")[0] in p] for f, p in FORMS.items()}}
    def blind(z, x):
        o = opts(x); c = win[(x["meta"]["type"], tuple(sorted(o)))]; return 0.5 if x["gold"] == 2 or c[o[0]] == c[o[1]] else float((0 if c[o[0]] > c[o[1]] else 1) == x["gold"])
    def load(z, name):
        d = json.load(open(H + f"out/{name}.json")); ch = np.full(z.N, -1)
        for id_, s0 in zip(d["ids"], d["s0"]): ch[z.ID[id_]] = int((np.array(s0[:3]) + np.array(d["s1"][id_][:3]))[:2].argmax())
        assert (ch >= 0).all(), name; return (ch == z.gold).astype(float)
    def bytype(z, w): return {k: np.array([(w[m] * f[m]).sum() / w[m].sum() if w[m].sum() > 0 else np.nan for m in z.TM]) * 100 for k, f in {**z.F, "base": z.base, "rule": z.rule}.items()}
U = dict(conf=Suite("conf", "suite_gconf.json", json.load(open(H + "out/g_conf_types.json"))["scored_types"], "gr_BASE_test"), dev=Suite("dev", "suite_gtest.json", json.load(open(H + "out/g_types.json"))["types"], "g_test_base"))
def stats(z, B, sd, sp):
    o = {}
    for f, ks in z.K.items():
        v = lambda key: float(np.nanmean(B[key][ks])); y = [np.mean([v((a, s)) for s in sd]) for a in ARMS]; pc = np.mean([v(("P14439", s)) for s in sp])
        for a, q in zip(ARMS, y): o[(f, a)] = q
        o[(f, "untrained")] = v("base"); o[(f, "entity-blind rule")] = v("rule"); o[(f, "P14439")] = pc; o[(f, "V14439 - V900")] = y[5] - y[1]; o[(f, "V14439 - V3600")] = y[5] - y[3]; o[(f, "V14439 - P14439")] = y[5] - pc; o[(f, "V14439 - rule")] = y[5] - v("rule")
        for i in range(5): o[(f, f"{ARMS[i + 1]} - {ARMS[i]}")] = y[i + 1] - y[i]
        o[(f, "slope per doubling up to 1,800")] = slope(y, LO); o[(f, "slope per doubling from 1,800")] = slope(y, HI); o[(f, "early minus late slope")] = slope(y, LO) - slope(y, HI)
    return o
rng = np.random.default_rng(0); R = {}
for u, z in U.items():
    pt = stats(z, z.bytype(np.ones(z.N)), SD, SP); D = collections.defaultdict(list)
    for _ in range(2000):
        b = np.bincount(rng.integers(0, z.NC, z.NC), minlength=z.NC).astype(float); w = b[z.c1] * np.where(z.c2 >= 0, b[np.maximum(z.c2, 0)], 1.0)
        for k, q in stats(z, z.bytype(w), [SD[i] for i in rng.integers(0, len(SD), len(SD))], [SP[i] for i in rng.integers(0, len(SP), len(SP))]).items(): D[k].append(q)
    r = {}
    for (f, k), q in pt.items(): v = np.array(D[(f, k)]); v = v[~np.isnan(v)]; r.setdefault(f, {})[k] = dict(value=round(q, 2), ci=[round(float(x), 2) for x in np.percentile(v, [2.5, 97.5])], p=round(float(max(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())), 1 / len(v))), 4))
    B = z.bytype(np.ones(z.N)); r["by_seed_MACRO"] = {a: [round(float(np.mean(B[(a, s)])), 1) for s in h.SEEDS[a]] for a in h.SEEDS}; r["questions"] = int(sum(m.sum() for m in z.TM)); r["types"] = len(z.types); r["clusters"] = z.NC; R[u] = r
P = {k: dict(R["conf"]["MACRO"][k]) for k in ("V14439 - V900", "V14439 - V3600")}; run = 0.0
for j, (k, e) in enumerate(sorted(P.items(), key=lambda kv: kv[1]["p"])): run = max(run, min(1.0, (2 - j) * e["p"])); e["p_holm"] = round(run, 4); e["supported"] = bool(run < 0.05 and e["value"] > 0)
R["primary"] = P; L = [f"Scaling at {h.STEPS} steps; conf {R['conf']['questions']} questions, dev {R['dev']['questions']}"] + [f"PRIMARY {k}: {e}" for k, e in P.items()]
for u in U:
    for f in U[u].K: L.append(f"{u} | {f}: " + " | ".join(f"{k} {e['value']} {e['ci']}" for k, e in R[u][f].items()))
    L.append(f"{u} by seed {R[u]['by_seed_MACRO']}")
print("\n".join(L)); json.dump(R, open(H + "out/h_scale_report.json", "w"), indent=1); open(H + "out/h_scale_report.txt", "w").write("\n".join(L) + "\n")
