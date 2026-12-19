#!/usr/bin/env python3
"""Report of the disease-diversity experiment, exactly as pre-registered in out/g_div_prereg.json (written before any ge_* run existed).
Nothing is computed until all 15 evaluations exist. Score: forced choice between the two directions (both option orders added) on directional questions
of the confirmatory test (validation entities).
  TWO   two-entity questions whose two entities are validation conditions ('which of Y1, Y2 has the stronger effect on target t'), pooled
  ONE   one-entity questions about a validation condition ('which of t1, t2 is affected more by Y'), pooled
  MACRO mean over the 23 scored question types
PRIMARY  ALL - FEW on TWO: the same 600 answers per type, about every training condition against eight of them.
Secondary: MID - FEW and ALL - MID on TWO | ALL - FEW on ONE and on MACRO | Spearman of the model's ranking of the unseen conditions (share of TWO
questions in which it calls a condition the stronger one) with the cohort's ranking, per arm | TWO split by whether the disease's own severity decides.
Intervals: 2,000 draws; validation clusters resampled (question weight = product of the multiplicities of its distinct clusters) and the five training
seeds resampled AS BLOCKS (the same seeds for the three arms in a draw), because the arms of a seed are matched: the same number of answers per type, the
same drug and variant answers, nested disease sets and the same training seed. The primary contrast is also given with seeds resampled independently
within each arm ('unpaired'). Two-sided bootstrap p. Aggregates only. Usage: python g72_div_report.py"""
import json, os, sys, importlib.util, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"
spec = importlib.util.spec_from_file_location("g70", H + "g70_div_run.py"); g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
ARMS, SEEDS = ["FEW", "MID", "ALL"], g.SEEDS
missing = [f"ge_{a}_s{s}" for a in ARMS for s in SEEDS if not os.path.exists(H + f"out/ge_{a}_s{s}_test.json")]
if missing: print(f"grid incomplete: {len(missing)} of {len(ARMS) * len(SEEDS)} evaluations missing, nothing is reported", missing[:6]); sys.exit(1)
C = json.load(open(H + "suite_gconf.json")); ST = json.load(open(H + "out/g_conf_types.json"))["scored_types"]; ID = {x["id"]: i for i, x in enumerate(C)}; N = len(C)
gold = np.array([x["gold"] for x in C]); typ = np.array([ST.index(x["meta"]["type"]) if x["meta"]["type"] in ST else -1 for x in C]); op = np.array([x["meta"]["type"].split("|")[0] for x in C])
EN = [g.ents(x["id"], x["meta"]["type"]) for x in C]; cond = np.array([all(g.kind[e] == "cond" for e in es) for es in EN]); dirq = gold != 2
TWO = dirq & (op == "col") & cond; ONE = dirq & (op == "row") & cond; ALLM = dirq & (typ >= 0)
CL = [x["meta"]["clusters"] for x in C]; names = sorted({c for cs in CL for c in cs}); cx = {c: i for i, c in enumerate(names)}; NC = len(names)
c1 = np.array([cx[cs[0]] for cs in CL]); c2 = np.array([cx[cs[1]] if len(cs) == 2 else -1 for cs in CL])
def load(name):
    d = json.load(open(H + f"out/{name}.json")); ch = np.full(N, -1)
    for id_, s0 in zip(d["ids"], d["s0"]): v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); ch[ID[id_]] = int(v[:2].argmax())
    assert (ch >= 0).all(), name; return ch
CH = {(a, k): load(f"ge_{a}_s{s}_test") for a in ARMS for k, s in enumerate(SEEDS)}; FC = {key: (c == gold).astype(float) for key, c in CH.items()}
T2 = g.T2; cell = {p: {(c["fam"], c["target"]): c["d"] for c in v["cands"]} for p, v in T2.items()}
def sev(e, f, t):
    v = [abs(d) for (ff, tt), d in cell[e].items() if ff == f and tt != t]; return float(np.mean(v)) if v else np.nan
def own_sev_right(i):
    tk = C[i]["id"].split("|"); j = [k for k, t in enumerate(tk) if t in g.FAM][-1]; f, t, e = tk[j], tk[j + 1], tk[j + 2:j + 4]; s0, s1 = sev(e[0], f, t), sev(e[1], f, t)
    if np.isnan(s0) or np.isnan(s1) or s0 == s1: return None
    p = int(s1 > s0); p = p if C[i]["meta"]["type"].split("|")[1] == "str" else 1 - p; return bool(p == gold[i])
SR = np.array([own_sev_right(i) if TWO[i] else None for i in range(N)], dtype=object); SEVR = TWO & np.array([v is True for v in SR]); SEVW = TWO & np.array([v is False for v in SR]); assert SEVR.sum() > 0 and SEVW.sum() > 0 and TWO.sum() > 0 and ONE.sum() > 0
def macro(fc, w): return float(np.nanmean([(w[(typ == k) & dirq] * fc[(typ == k) & dirq]).sum() / w[(typ == k) & dirq].sum() if w[(typ == k) & dirq].sum() > 0 else np.nan for k in range(len(ST))])) * 100
def acc(arm, mask, w, pick): return float(np.mean([macro(FC[(arm, k)], w) if mask is None else 100 * (w[mask] * FC[(arm, k)][mask]).sum() / w[mask].sum() for k in pick[arm]]))
rng = np.random.default_rng(0); ONEW = np.ones(N); NS = len(SEEDS); FULL = {a: list(range(NS)) for a in ARMS}; DRAWS, DRAWS_U = [], []
for _ in range(2000):
    b = np.bincount(rng.integers(0, NC, NC), minlength=NC).astype(float); w = b[c1] * np.where((c2 >= 0) & (c2 != c1), b[np.maximum(c2, 0)], 1.0); blk = list(rng.integers(0, NS, NS))
    DRAWS.append((w, {a: blk for a in ARMS})); DRAWS_U.append((w, {a: list(rng.integers(0, NS, NS)) for a in ARMS}))
def est(fn, draws=None):
    p0 = fn(ONEW, FULL); v = np.array([fn(w, pk) for w, pk in (draws or DRAWS)]); v = v[~np.isnan(v)]; pv = min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())); return dict(value=round(p0, 2), ci=[round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)], p=round(float(max(pv, 1 / len(v))), 4))
MASK = dict(TWO=TWO, ONE=ONE, MACRO=None, TWO_severity_decides=SEVR, TWO_severity_wrong=SEVW); R = dict(questions={k: (int(v.sum()) if v is not None else int(ALLM.sum())) for k, v in MASK.items()}, arms={}, contrasts={})
for a in ARMS: R["arms"][a] = {k: est(lambda w, pk, a=a, m=m: acc(a, m, w, pk)) for k, m in MASK.items()}; R["arms"][a]["by_seed_TWO"] = [round(acc(a, TWO, ONEW, {a: [k]}), 1) for k in range(NS)]
for x, y, k in (("ALL", "FEW", "TWO"), ("MID", "FEW", "TWO"), ("ALL", "MID", "TWO"), ("ALL", "FEW", "ONE"), ("ALL", "FEW", "MACRO"), ("ALL", "FEW", "TWO_severity_decides"), ("ALL", "FEW", "TWO_severity_wrong")):
    R["contrasts"][f"{x} - {y} on {k}"] = est(lambda w, pk, x=x, y=y, k=k: acc(x, MASK[k], w, pk) - acc(y, MASK[k], w, pk))
P1 = R["contrasts"]["ALL - FEW on TWO"]; P1["supported"] = bool(P1["p"] < 0.05 and P1["value"] > 0); R["primary_unpaired_seeds"] = est(lambda w, pk: acc("ALL", TWO, w, pk) - acc("FEW", TWO, w, pk), DRAWS_U)
# ranking of the unseen conditions
ix = np.where(TWO)[0]; ents = sorted({e for i in ix for e in EN[i]}); ex = {e: j for j, e in enumerate(ents)}; E0 = np.array([ex[EN[i][0]] for i in ix]); E1 = np.array([ex[EN[i][1]] for i in ix]); strong = np.array([C[i]["meta"]["type"].split("|")[1] == "str" for i in ix])
def share(ch):
    w = np.zeros(len(ents)); n = np.zeros(len(ents)); first = np.where(strong, ch == 0, ch == 1); np.add.at(w, E0, first); np.add.at(w, E1, ~first); np.add.at(n, E0, 1); np.add.at(n, E1, 1); return w / np.maximum(n, 1)
def spear(u, v): return float(np.corrcoef(np.argsort(np.argsort(u)), np.argsort(np.argsort(v)))[0, 1])
WT = share(gold[ix]); R["ranking"] = dict(conditions=len(ents), spearman_with_cohort={a: [round(spear(share(CH[(a, k)][ix]), WT), 2) for k in range(NS)] for a in ARMS})
sel = {a: [json.load(open(H + f"out/ge_{a}_s{s}_sel.json"))["distinct_conditions_named"] for s in SEEDS] for a in ARMS}; R["distinct_training_conditions"] = sel
L = [f"Disease-diversity experiment, 600 answers, {NS} seeds per arm; distinct training conditions named {sel}; questions {R['questions']}",
     f"PRIMARY ALL - FEW on two-disease questions: {P1['value']:+.2f} {P1['ci']}  p {P1['p']}  supported {P1['supported']}   (pre-registered expectation: at least +4) | seeds resampled independently: {R['primary_unpaired_seeds']['ci']} p {R['primary_unpaired_seeds']['p']}",
     "arms on TWO: " + " | ".join(f"{a} {R['arms'][a]['TWO']['value']} {R['arms'][a]['TWO']['ci']} seeds {R['arms'][a]['by_seed_TWO']}" for a in ARMS),
     " | ".join(f"{k}: {v['value']:+.2f} {v['ci']} p {v['p']}" for k, v in R["contrasts"].items() if k != "ALL - FEW on TWO"),
     "arms on ONE / MACRO: " + " | ".join(f"{a} {R['arms'][a]['ONE']['value']} / {R['arms'][a]['MACRO']['value']}" for a in ARMS),
     f"ranking of {len(ents)} unseen conditions, Spearman with the cohort, by seed: {R['ranking']['spearman_with_cohort']}   (expectation: ALL above FEW by at least 0.10)"]
print("\n".join(L)); json.dump(R, open(H + "out/g_div_report.json", "w"), indent=1); open(H + "out/g_div_report.txt", "w").write("\n".join(L) + "\n")
