#!/usr/bin/env python3
"""EXPLORATORY contrasts on the disease-diversity grid, written AFTER its pre-registered report (out/g_div_report.json) was read (2026-12-14).
The pre-registered primary (ALL - FEW) was not supported; the middle arm (24 diseases) came out highest. Nothing here was pre-registered: MID - ALL and
MID - FEW on every mask, the same blocked bootstrap as g72_div_report.py (clusters and seed blocks), per-seed values, and how often each disease is named.
Usage: python g73_div_extra.py -> out/g_div_extra.json"""
import json, os, importlib.util, collections, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"
spec = importlib.util.spec_from_file_location("g70", H + "g70_div_run.py"); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
ARMS, SEEDS = ["FEW", "MID", "ALL"], g.SEEDS; NS = len(SEEDS)
C = json.load(open(H + "suite_gconf.json")); ST = json.load(open(H + "out/g_conf_types.json"))["scored_types"]; ID = {x["id"]: i for i, x in enumerate(C)}; N = len(C)
gold = np.array([x["gold"] for x in C]); typ = np.array([ST.index(x["meta"]["type"]) if x["meta"]["type"] in ST else -1 for x in C]); op = np.array([x["meta"]["type"].split("|")[0] for x in C])
EN = [g.ents(x["id"], x["meta"]["type"]) for x in C]; cond = np.array([all(g.kind[e] == "cond" for e in es) for es in EN]); dirq = gold != 2
CL = [x["meta"]["clusters"] for x in C]; names = sorted({c for cs in CL for c in cs}); cx = {c: i for i, c in enumerate(names)}; NC = len(names)
c1 = np.array([cx[cs[0]] for cs in CL]); c2 = np.array([cx[cs[1]] if len(cs) == 2 else -1 for cs in CL])
def load(name):
    d = json.load(open(H + f"out/{name}.json")); ch = np.full(N, -1)
    for id_, s0 in zip(d["ids"], d["s0"]): v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); ch[ID[id_]] = int(v[:2].argmax())
    return (ch == gold).astype(float)
FC = {(a, k): load(f"ge_{a}_s{s}_test") for a in ARMS for k, s in enumerate(SEEDS)}
MASK = {"two-disease": dirq & (op == "col") & cond, "one-disease, two targets": dirq & (op == "row") & cond, "single effect": dirq & (op == "sgn") & cond, "effect modification": dirq & (op == "con") & cond,
        "drug and variant questions": dirq & ~cond & (typ >= 0), "macro over 23 types": None}
TM = [(typ == k) & dirq for k in range(len(ST))]
def macro(fc, w): return 100 * float(np.nanmean([(w[m] * fc[m]).sum() / w[m].sum() if w[m].sum() > 0 else np.nan for m in TM]))
def acc(a, mk, w, pick): return float(np.mean([macro(FC[(a, k)], w) if MASK[mk] is None else 100 * (w[MASK[mk]] * FC[(a, k)][MASK[mk]]).sum() / w[MASK[mk]].sum() for k in pick]))
rng = np.random.default_rng(1); ONE = np.ones(N); DR = []
for _ in range(2000):
    b = np.bincount(rng.integers(0, NC, NC), minlength=NC).astype(float); DR.append((b[c1] * np.where((c2 >= 0) & (c2 != c1), b[np.maximum(c2, 0)], 1.0), list(rng.integers(0, NS, NS))))
R = dict(note="exploratory, written after the pre-registered report was read", contrasts={}, by_seed={}, named={})
for mk in MASK:
    R["by_seed"][mk] = {a: [round(acc(a, mk, ONE, [k]), 1) for k in range(NS)] for a in ARMS}
    for x, y in (("MID", "ALL"), ("MID", "FEW"), ("ALL", "FEW")):
        f = lambda w, pk: acc(x, mk, w, pk) - acc(y, mk, w, pk); v = np.array([f(w, pk) for w, pk in DR]); v = v[~np.isnan(v)]; d = [R["by_seed"][mk][x][k] - R["by_seed"][mk][y][k] for k in range(NS)]
        R["contrasts"][f"{x} - {y} | {mk}"] = dict(value=round(f(ONE, list(range(NS))), 2), ci=[round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)], p=round(float(min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))), 4), seeds_positive=int(sum(u > 0 for u in d)))
    print(f"{mk:28s} " + " | ".join(f"{a} {np.mean(R['by_seed'][mk][a]):5.1f} {R['by_seed'][mk][a]}" for a in ARMS)); print("    " + " | ".join(f"{k.split(' | ')[0]}: {v['value']:+.2f} {v['ci']} p {v['p']} ({v['seeds_positive']}/{NS} seeds)" for k, v in R["contrasts"].items() if k.endswith("| " + mk)))
idx = {x["id"]: i for i, x in enumerate(g.POOL)}
for a in ARMS:
    per = []
    for s in SEEDS:
        ids = json.load(open(H + f"out/ge_{a}_s{s}_sel.json"))["ids"]; cnt = collections.Counter(e for i in ids if g.COND_TYPE[g.POOL[idx[i]]["meta"]["type"]] for e in g.ENT[idx[i]])
        two = collections.Counter(e for i in ids if g.POOL[idx[i]]["meta"]["type"].startswith("col|") and g.COND_TYPE[g.POOL[idx[i]]["meta"]["type"]] for e in g.ENT[idx[i]]); per.append((len(cnt), float(np.median(list(cnt.values()))), float(np.median(list(two.values()))) if two else 0.0, len(two)))
    R["named"][a] = dict(distinct_conditions=[p[0] for p in per], median_answers_naming_a_condition=[p[1] for p in per], median_two_disease_answers_naming_a_condition=[p[2] for p in per], conditions_in_two_disease_answers=[p[3] for p in per])
    print(f"{a}: distinct conditions {R['named'][a]['distinct_conditions']} | median answers naming one condition {R['named'][a]['median_answers_naming_a_condition']} | in two-disease answers: {R['named'][a]['conditions_in_two_disease_answers']} conditions, median {R['named'][a]['median_two_disease_answers_naming_a_condition']}")
json.dump(R, open(H + "out/g_div_extra.json", "w"), indent=1)
