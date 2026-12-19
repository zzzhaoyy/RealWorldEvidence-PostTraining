#!/usr/bin/env python3
"""xp51: name-masked test (xp50_mask_suite.py, predictions in out/xp_mask_prereg.json). For the untrained model, the full-pool models (gv_V14439 seeds 20 to 22) and the
permuted control (gv_P14439 seed 20): forced-choice accuracy on the same validation-entity questions WITH the entity's name (existing evaluations) and WITHOUT it.
One-entity questions are split by what the training entities answered on the same template (xp_states.py). Intervals: entity clusters resampled, 2,000 draws.
Usage: python xp/xp51_mask_report.py -> out/xp_mask_report.json"""
import sys, os, json, numpy as np
HX = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, HX); import xp_common as X, xp_states as ST
H = X.H; need = ["xm_base", "xm_V_s20", "xm_V_s21", "xm_V_s22", "xm_P_s20"]; miss = [n for n in need if not os.path.exists(H + f"out/{n}.json")]
if miss: print("evaluations missing, nothing reported:", miss); sys.exit(1)
M = json.load(open(HX + "suite_mask.json")); C = X.load_suite("suite_gconf.json"); CI = {x["id"]: i for i, x in enumerate(C)}; idx = np.array([CI[x["id"][5:]] for x in M]); gold = np.array([x["gold"] for x in M]); op = np.array([x["meta"]["type"].split("|")[0] for x in M])
named = {"untrained": ["gr_BASE_test"], "trained": [f"gv_V14439_s{s}_conf" for s in (20, 21, 22)], "permuted": ["gv_P14439_s20_conf"]}; masked = {"untrained": ["xm_base"], "trained": [f"xm_V_s{s}" for s in (20, 21, 22)], "permuted": ["xm_P_s20"]}
A = {("named", k): np.mean([(X.scores(n, C)[0][idx] == gold) for n in v], 0) for k, v in named.items()}; A.update({("masked", k): np.mean([(X.scores(n, M)[0] == gold) for n in v], 0) for k, v in masked.items()})
NONE = {k: np.mean([(X.scores(n, M)[1] == 2) for n in v], 0) for k, v in masked.items()}
st = [ST.states(C[i]) if o != "col" else ("-", "-", 0) for i, o in zip(idx, op)]; d = np.array([s[0] for s in st]); ind = np.array([s[1] for s in st])
cl = [C[i]["meta"]["clusters"] for i in idx]; nm = sorted({c for c_ in cl for c in c_}); ix = {c: i for i, c in enumerate(nm)}; c1 = np.array([ix[c[0]] for c in cl]); c2 = np.array([ix[c[1]] if len(c) == 2 else -1 for c in cl]); rng = np.random.default_rng(0)
W = [np.bincount(rng.integers(0, len(nm), len(nm)), minlength=len(nm)).astype(float) for _ in range(2000)]; W = [b[c1] * np.where(c2 >= 0, b[np.maximum(c2, 0)], 1.0) for b in W]
def val(y, m):
    v = 100 * float(y[m].mean()); bs = np.array([100 * (w[m] * y[m]).sum() / w[m].sum() for w in W if w[m].sum() > 0]); return dict(value=round(v, 1), ci=[round(float(x), 1) for x in np.percentile(bs, [2.5, 97.5])])
GROUPS = [("two entities", op == "col"), ("one entity, two targets: all", op == "row"), ("   same answer as most training entities", (op == "row") & (d == "S")), ("   other answer than most training entities", (op == "row") & (d == "C")),
          ("   template absent from the pool", (op == "row") & (d == "A")), ("effect modification: all", op == "con"), ("single effect: all", op == "sgn"), ("   same answer as most training entities ", (op == "sgn") & (d == "S")), ("   other answer than most training entities ", (op == "sgn") & (d == "C")), ("   template absent from the pool ", (op == "sgn") & (d == "A"))]
R = {"prereg": json.load(open(H + "out/xp_mask_prereg.json")), "groups": {}}
print(f"{'':48s} n     | untrained named > masked | trained named > masked | permuted named > masked | trained: named minus masked | masked: trained minus untrained")
for g, m in GROUPS:
    if m.sum() == 0: continue
    r = {"n": int(m.sum())}
    for k in ("untrained", "trained", "permuted"): r[k] = dict(named=val(A[("named", k)], m), masked=val(A[("masked", k)], m), masked_says_no_clear_difference=round(100 * float(NONE[k][m].mean()), 1))
    r["trained: named minus masked"] = val(A[("named", "trained")] - A[("masked", "trained")], m); r["masked: trained minus untrained"] = val(A[("masked", "trained")] - A[("masked", "untrained")], m); R["groups"][g.strip() + (" (single effect)" if g.endswith(" ") else "")] = r
    f = lambda k: f"{r[k]['named']['value']:5.1f} > {r[k]['masked']['value']:5.1f}"
    print(f"{g:48s} {r['n']:5d} | {f('untrained'):24s} | {f('trained'):22s} | {f('permuted'):23s} | {r['trained: named minus masked']['value']:+6.1f} {r['trained: named minus masked']['ci']} | {r['masked: trained minus untrained']['value']:+6.1f} {r['masked: trained minus untrained']['ci']}")
json.dump(R, open(H + "out/xp_mask_report.json", "w"), indent=1)
