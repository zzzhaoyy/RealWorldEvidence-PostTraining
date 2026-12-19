#!/usr/bin/env python3
"""Is the cohort's comorbidity structure the link along which answers carry over to unseen diseases? (2026-12-14, development analysis, test entities)
Question 2026-12-14. Two-entity questions about conditions never trained on: 'which of Y1, Y2 has the stronger effect on target t'.
NEIGHBOUR RULE (uses no answer about Y1 or Y2): the K training conditions most comorbid with Y, where comorbidity(X, Y) = log rate ratio of a NEW diagnosis
of Y in people with X, read from the TRAINING condition's own row of the effect table and double-centred (minus the row mean of X and the column mean of Y),
so that it measures the specific link and not how sick people with X are in general. The rule answers with the entity whose neighbours have the larger mean
|effect| on (family, t). A rule that ignores the entities scores 50 on these questions by construction.
Reported: accuracy of the rule; for the untrained model and the development runs (equal per type, 300 to 1,200 answers): accuracy where the rule is right
and where it is wrong, and agreement with the rule. If training gains come from carrying evidence over to similar diseases, they sit where the rule is right
and the trained model agrees with the rule more than the untrained one.
Intervals: test entity clusters resampled (2,000 draws; a question weighted by the product of the multiplicities of its two clusters). Aggregates only.
Usage: python g42_neighbour_rule.py -> out/g_neighbour_rule.json"""
import json, os, collections, hashlib, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; T = json.load(open(H + "suite_gtest.json")); T2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json")); K = 5
name = {p: v["entity"] for p, v in T2.items()}; kind = {p: v["kind"] for p, v in T2.items()}; TC = [p for p, v in T2.items() if v["split"] == "train" and v["kind"] == "cond"]; ALLC = [p for p in T2 if kind[p] == "cond"]
cell = {p: {(c["fam"], c["target"]): c["d"] for c in v["cands"]} for p, v in T2.items()}
raw = {(x, y): cell[x][("C2D", name[y])] for x in TC for y in ALLC if y != x and ("C2D", name[y]) in cell[x]}
rowm = {x: float(np.mean([v for (a, b), v in raw.items() if a == x])) for x in TC if any(a == x for a, b in raw)}; cv = collections.defaultdict(list)
for (a, b), v in raw.items(): cv[b].append(v)
colm = {y: float(np.mean(v)) for y, v in cv.items()}; gm = float(np.mean(list(raw.values())))
def com(x, y, placebo=False):
    if placebo: return int(hashlib.blake2b(f"placebo|{x}|{y}".encode(), digest_size=6).hexdigest(), 16) / 2 ** 48
    return raw[(x, y)] - rowm[x] - colm[y] + gm if (x, y) in raw else None
FAM = {"C2D", "C2B", "B2C", "R2B", "G2B", "G2D", "G2C"}
def rule(x, placebo=False):
    tk = x["id"].split("|"); i = [k for k, t in enumerate(tk) if t in FAM][-1]; f, t, ents = tk[i], tk[i + 1], tk[i + 2:]; sc = []
    for e in ents:
        c = sorted([(com(z, e, placebo), z) for z in TC if com(z, e, placebo) is not None and (f, t) in cell[z]], reverse=True)[:K]
        if len(c) < K: return None
        sc.append(float(np.mean([abs(cell[z][(f, t)]) for _, z in c])))
    if sc[0] == sc[1]: return None
    p = int(sc[1] > sc[0]); return p if x["meta"]["type"].split("|")[1] == "str" else 1 - p
IDX = [i for i, x in enumerate(T) if x["meta"]["type"].startswith("col|") and x["gold"] != 2 and x["meta"]["pid"].startswith("C_")]
RU = {i: rule(T[i]) for i in IDX}; PL = {i: rule(T[i], True) for i in IDX}; IDX = [i for i in IDX if RU[i] is not None and PL[i] is not None]
gold = np.array([T[i]["gold"] for i in IDX]); ru = np.array([RU[i] for i in IDX]); pl = np.array([PL[i] for i in IDX]); right = ru == gold
cls = sorted({c for i in IDX for c in (T[i]["meta"]["cluster"], T[i]["meta"]["cluster_b"])}); cx = {c: k for k, c in enumerate(cls)}
c1 = np.array([cx[T[i]["meta"]["cluster"]] for i in IDX]); c2 = np.array([cx[T[i]["meta"]["cluster_b"]] for i in IDX]); rng = np.random.default_rng(0)
W = [(lambda b: b[c1] * np.where(c2 != c1, b[c2], 1.0))(np.bincount(rng.integers(0, len(cls), len(cls)), minlength=len(cls)).astype(float)) for _ in range(2000)]
def est(fn):
    v = np.array([fn(w) for w in W]); v = v[~np.isnan(v)]; return [round(float(fn(np.ones(len(IDX)))), 1), round(float(np.percentile(v, 2.5)), 1), round(float(np.percentile(v, 97.5)), 1)]
def wm(v, w, m=None): m = np.ones(len(IDX), bool) if m is None else m; return 100 * float((w[m] * v[m]).sum() / w[m].sum()) if w[m].sum() > 0 else np.nan
ID = {x["id"]: i for i, x in enumerate(T)}
def choice(nm):
    d = json.load(open(H + f"out/{nm}.json")); ch = {}
    for id_, s0 in zip(d["ids"], d["s0"]): v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); ch[ID[id_]] = int(v[:2].argmax())
    return np.array([ch[i] for i in IDX])
R = dict(questions=len(IDX), K=K, clusters=len(cls), rule=dict(accuracy=est(lambda w: wm((ru == gold).astype(float), w)), placebo=est(lambda w: wm((pl == gold).astype(float), w)), share_right=round(100 * float(right.mean()), 1)), models={})
print(f"{len(IDX)} two-entity questions about conditions never trained on | neighbour rule {R['rule']['accuracy']} | placebo neighbours {R['rule']['placebo']} | entity-blind 50")
MODELS = [("untrained", ["g_test_base"])] + [(f"equal per type, {300 * r} answers", [f"g_BAL_s{s}_r{r}_test" for s in (0, 1)]) for r in (1, 2, 3, 4)] + [(f"random draws, {300 * r} answers", [f"g_PROP_s{s}_r{r}_test" for s in (0, 1)]) for r in (1, 4)]
base = choice("g_test_base")
for label, files in MODELS:
    C = [choice(f) for f in files if os.path.exists(H + f"out/{f}.json")]
    if not C: continue
    acc = lambda w, m=None: float(np.mean([wm((c == gold).astype(float), w, m) for c in C])); agr = lambda w: float(np.mean([wm((c == ru).astype(float), w) for c in C]))
    r = dict(runs=len(C), accuracy=est(acc), where_rule_right=est(lambda w: acc(w, right)), where_rule_wrong=est(lambda w: acc(w, ~right)), agreement_with_rule=est(agr),
             agreement_with_placebo=est(lambda w: float(np.mean([wm((c == pl).astype(float), w) for c in C]))),
             gain_where_right=est(lambda w: acc(w, right) - wm((base == gold).astype(float), w, right)), gain_where_wrong=est(lambda w: acc(w, ~right) - wm((base == gold).astype(float), w, ~right)))
    R["models"][label] = r
    print(f"  {label:32s} acc {r['accuracy'][0]:5.1f} | rule right {r['where_rule_right'][0]:5.1f} | rule wrong {r['where_rule_wrong'][0]:5.1f} | agrees with rule {r['agreement_with_rule'][0]:5.1f} (placebo {r['agreement_with_placebo'][0]:5.1f}) | gain: right {r['gain_where_right']}, wrong {r['gain_where_wrong']}")
json.dump(R, open(H + "out/g_neighbour_rule.json", "w"), indent=1)
