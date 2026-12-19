#!/usr/bin/env python3
"""Report of the depth replication, exactly as pre-registered in out/g_depth_prereg.json (written before any gf_* run existed).
Nothing is computed until all 24 evaluations exist. Score: forced choice between the two directions (both option orders added) on directional questions
of the confirmatory test (validation entities).
  TWO   two-entity questions whose two entities are validation conditions, pooled      MACRO  mean over the 23 scored question types
  ONE   one-entity questions about a validation condition, pooled
PRIMARY 1  K24 - ALL on TWO      PRIMARY 2  K24 - ALL on MACRO      (seeds 10 to 17; Holm over the two; supported with adjusted p < 0.05 and a positive value)
Secondary: K24 - ALL on ONE | number of seeds in which K24 is above ALL | the curve K12, K24, K40, ALL on seeds 10 to 13 | Spearman of the model's ranking
of the unseen conditions with the cohort's, per arm and seed.
Intervals: 2,000 draws; validation clusters resampled (question weight = product of the multiplicities of its distinct clusters) and the training seeds
resampled as blocks (the same seeds for all arms in a draw; the arms of a seed are matched). The primaries are also given with seeds resampled
independently within each arm. Two-sided bootstrap p. Aggregates only. Usage: python g82_depth_report.py"""
import json, os, sys, importlib.util, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"
spec = importlib.util.spec_from_file_location("g80", H + "g80_depth_run.py"); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
ARMS = ["K12", "K24", "K40", "ALL"]; S8 = list(g.SEEDS["K24"]); S4 = list(g.SEEDS["K12"]); assert g.SEEDS["ALL"] == g.SEEDS["K24"] and g.SEEDS["K40"] == g.SEEDS["K12"] and set(S4) <= set(S8)
missing = [f"gf_{a}_s{s}" for a in ARMS for s in g.SEEDS[a] if not os.path.exists(H + f"out/gf_{a}_s{s}_test.json")]
if missing: print(f"grid incomplete: {len(missing)} of {sum(len(g.SEEDS[a]) for a in ARMS)} evaluations missing, nothing is reported", missing[:6]); sys.exit(1)
C = json.load(open(H + "suite_gconf.json")); ST = json.load(open(H + "out/g_conf_types.json"))["scored_types"]; ID = {x["id"]: i for i, x in enumerate(C)}; N = len(C)
gold = np.array([x["gold"] for x in C]); typ = np.array([ST.index(x["meta"]["type"]) if x["meta"]["type"] in ST else -1 for x in C]); op = np.array([x["meta"]["type"].split("|")[0] for x in C])
EN = [g.ents(x["id"], x["meta"]["type"]) for x in C]; cond = np.array([all(g.kind[e] == "cond" for e in es) for es in EN]); dirq = gold != 2
MASK = dict(TWO=dirq & (op == "col") & cond, ONE=dirq & (op == "row") & cond, MACRO=None); assert MASK["TWO"].sum() > 0 and MASK["ONE"].sum() > 0
CL = [x["meta"]["clusters"] for x in C]; names = sorted({c for cs in CL for c in cs}); cx = {c: i for i, c in enumerate(names)}; NC = len(names)
c1 = np.array([cx[cs[0]] for cs in CL]); c2 = np.array([cx[cs[1]] if len(cs) == 2 else -1 for cs in CL])
def load(name):
    d = json.load(open(H + f"out/{name}.json")); ch = np.full(N, -1)
    for id_, s0 in zip(d["ids"], d["s0"]): v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); ch[ID[id_]] = int(v[:2].argmax())
    assert (ch >= 0).all(), name; return ch
CH = {(a, s): load(f"gf_{a}_s{s}_test") for a in ARMS for s in g.SEEDS[a]}; FC = {k: (c == gold).astype(float) for k, c in CH.items()}; TM = [(typ == k) & dirq for k in range(len(ST))]
def macro(fc, w): return 100 * float(np.mean([(w[m] * fc[m]).sum() / w[m].sum() for m in TM if w[m].sum() > 0]))
def acc(a, mk, w, seeds): return float(np.mean([macro(FC[(a, s)], w) if MASK[mk] is None else 100 * (w[MASK[mk]] * FC[(a, s)][MASK[mk]]).sum() / w[MASK[mk]].sum() for s in seeds]))
rng = np.random.default_rng(0); ONEW = np.ones(N); DR = []
for _ in range(2000):
    b = np.bincount(rng.integers(0, NC, NC), minlength=NC).astype(float); w = b[c1] * np.where((c2 >= 0) & (c2 != c1), b[np.maximum(c2, 0)], 1.0)
    DR.append((w, [S8[i] for i in rng.integers(0, 8, 8)], [S8[i] for i in rng.integers(0, 8, 8)], [S4[i] for i in rng.integers(0, 4, 4)]))
def est(fn, full):
    v = np.array([fn(*d) for d in DR]); v = v[~np.isnan(v)]; return dict(value=round(fn(ONEW, full, full, S4), 2), ci=[round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)], p=round(float(max(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())), 1 / len(v))), 4))
R = dict(questions={k: int(v.sum()) if v is not None else int(sum(m.sum() for m in TM)) for k, v in MASK.items()}, primary={}, secondary={}, arms={}, curve={})
for mk in ("TWO", "MACRO", "ONE"):
    e = est(lambda w, blk, ind, s4, mk=mk: acc("K24", mk, w, blk) - acc("ALL", mk, w, blk), S8); e["unpaired"] = est(lambda w, blk, ind, s4, mk=mk: acc("K24", mk, w, blk) - acc("ALL", mk, w, ind), S8)["ci"]
    e["by_seed"] = [round(acc("K24", mk, ONEW, [s]) - acc("ALL", mk, ONEW, [s]), 1) for s in S8]; e["seeds_positive"] = int(sum(v > 0 for v in e["by_seed"])); (R["primary"] if mk != "ONE" else R["secondary"])[f"K24 - ALL on {mk}"] = e
ps = sorted(R["primary"].items(), key=lambda kv: kv[1]["p"]); run = 0.0
for j, (k, e) in enumerate(ps): run = max(run, min(1.0, (len(ps) - j) * e["p"])); e["p_holm"] = round(run, 4); e["supported"] = bool(run < 0.05 and e["value"] > 0)
for a in ARMS: R["arms"][a] = {mk: dict(mean=round(acc(a, mk, ONEW, g.SEEDS[a]), 2), by_seed=[round(acc(a, mk, ONEW, [s]), 1) for s in g.SEEDS[a]]) for mk in MASK}
for mk in ("TWO", "MACRO", "ONE"):
    R["curve"][mk] = {a: est(lambda w, blk, ind, s4, a=a, mk=mk: acc(a, mk, w, s4), S8) for a in ARMS}
    for a in ARMS: R["curve"][mk][a]["value"] = round(acc(a, mk, ONEW, S4), 2)
ix = np.where(MASK["TWO"])[0]; ents = sorted({e for i in ix for e in EN[i]}); ex = {e: j for j, e in enumerate(ents)}; E0 = np.array([ex[EN[i][0]] for i in ix]); E1 = np.array([ex[EN[i][1]] for i in ix]); strong = np.array([C[i]["meta"]["type"].split("|")[1] == "str" for i in ix])
def share(ch):
    w = np.zeros(len(ents)); n = np.zeros(len(ents)); first = np.where(strong, ch == 0, ch == 1); np.add.at(w, E0, first); np.add.at(w, E1, ~first); np.add.at(n, E0, 1); np.add.at(n, E1, 1); return w / np.maximum(n, 1)
def spear(u, v): return float(np.corrcoef(np.argsort(np.argsort(u)), np.argsort(np.argsort(v)))[0, 1])
WT = share(gold[ix]); R["ranking"] = {a: [round(spear(share(CH[(a, s)][ix]), WT), 2) for s in g.SEEDS[a]] for a in ARMS}
R["distinct_training_conditions"] = {a: [json.load(open(H + f"out/gf_{a}_s{s}_sel.json"))["distinct_conditions_named"] for s in g.SEEDS[a]] for a in ARMS}
L = [f"Depth replication, 600 answers; distinct training conditions {R['distinct_training_conditions']}; questions {R['questions']}"]
for k, e in R["primary"].items(): L.append(f"PRIMARY {k}: {e['value']:+.2f} {e['ci']}  p {e['p']}  holm {e['p_holm']}  supported {e['supported']} | seeds above {e['seeds_positive']}/8 {e['by_seed']} | seeds resampled independently {e['unpaired']}")
for k, e in R["secondary"].items(): L.append(f"secondary {k}: {e['value']:+.2f} {e['ci']}  p {e['p']} | seeds above {e['seeds_positive']}/8")
for mk in ("TWO", "MACRO", "ONE"): L.append(f"curve on {mk} (seeds 10 to 13): " + " | ".join(f"{a} {R['curve'][mk][a]['value']} {R['curve'][mk][a]['ci']}" for a in ARMS))
L.append("arm means over their own seeds: " + " | ".join(f"{a} TWO {R['arms'][a]['TWO']['mean']} ONE {R['arms'][a]['ONE']['mean']} MACRO {R['arms'][a]['MACRO']['mean']}" for a in ARMS))
L.append(f"ranking of {len(ents)} unseen conditions, Spearman with the cohort, by seed: {R['ranking']}")
print("\n".join(L)); json.dump(R, open(H + "out/g_depth_report.json", "w"), indent=1); open(H + "out/g_depth_report.txt", "w").write("\n".join(L) + "\n")
