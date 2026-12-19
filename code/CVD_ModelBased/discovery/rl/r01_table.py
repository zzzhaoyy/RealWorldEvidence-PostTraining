#!/usr/bin/env python3
"""RL feasibility trial, step 1 — the offline table. After this step, training and evaluation never touch the data again.

For every problem (one entity) it gathers the random candidate claims of all pools (out/baseline/pool_s?.json: each has its region-D estimate through the gate),
asks the judge once for the held-out verdict of every candidate (two held-out regions, labels only), and stores per candidate:
  text     short description shown to the policy (no numbers)
  key      shape of the hypothesis (form, estimate type, differing dimension)
  p        plug-in probabilities of the three conclusions given region D (dv_spec.plug_in)
  score    what an analyst sees after computing it in region D: P(decided) * |p - base|^2   (expected reward; no held-out information)
  v        held-out verdict label;  r = Brier(base, v) - Brier(p, v) if decided else 0     (the reward of submitting it)
base = frequencies of the three conclusions among decided candidates of the same shape on the TRAINING entities only.
Usage: TB_FOLD=D python rl/r01_table.py [workers=24]  ->  out/rl/table.json, out/rl/base_prior.json"""
import sys, os, json, glob, math, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import dv_env as E, dv_spec as S, dv_score as SC, dv_prior_base as PB
W = int(sys.argv[1]) if len(sys.argv) > 1 else 24; OUT = E.OUT + "rl/"
def est_txt(e):
    t = e["type"]; w = "" if str(e.get("where", "all")) in ("all", "None", "") else f" [among {e['where']}]"
    if t == "gen_out": return f"odds of {e['outcome']} per allele of {e['variant']}{w}"
    if t == "gen_bio": return f"{e['biomarker']} level per allele of {e['variant']}{w}"
    if t == "rate": return f"new {e['outcome']}, {e['high']} vs {e['low']}{w}"
    if t == "mean": return f"mean {e['var']}, {e['high']} vs {e['low']}{w}"
    if t == "hr": return f"hazard of new {e['outcome']} by {e['exposure']}{w}"
    if t == "drug_bio": return f"change in {e['biomarker']} after starting {e['drug_class']}{w}"
    return f"{e['outcome']}, starters of {e['class_a']} vs starters of {e['class_b']}{w}"
def cand_txt(c):
    if c["form"] == "effect": return "effect: " + est_txt(c["E"])
    return "stronger of: (A) " + est_txt(c["A"]) + " | (B) " + est_txt(c["B"])
def pdec(d, se, scale):
    m = S.MARGIN[scale]; sh = S.KAPPA * se; tau = math.hypot(se, sh); thr = max(m, S.ZMIN * sh); c0 = m - 1.96 * sh
    return (1 - S.ncdf((thr - d) / tau)) + S.ncdf((-thr - d) / tau) + ((S.ncdf((c0 - d) / tau) - S.ncdf((-c0 - d) / tau)) if c0 > 0 else 0)
cand = collections.defaultdict(dict)
for f in sorted(glob.glob(E.OUT + "baseline/pool_s?.json")):
    for x in json.load(open(f)):
        for c in x["claims"]: cand[x["pid"]].setdefault(c["family"], c)
ALL = {fam: SC.canon(c["claim"])[0] for d in cand.values() for fam, c in d.items()}; print("problems", len(cand), "candidates", sum(len(d) for d in cand.values()), "unique claims", len(ALL), flush=True)
V = SC.judge(ALL, "rl_table", workers=W)
def verdict(c): return SC.orient(V.get(c["family"], "na"), SC.canon(c["claim"])[1])
train = set(E.PIDS["train"]); cnt = collections.defaultdict(lambda: [1.0, 1.0, 1.0])
for pid, d in cand.items():
    if pid in train:
        for c in d.values():
            v = verdict(c)
            if v in (0, 1, 2): cnt[PB.key(c["claim"])][v] += 1
BASE = {}
for k, n in cnt.items():
    if k[0] == "contrast": m = (n[0] + n[1]) / 2; n = [m, m, n[2]]
    BASE["|".join(k)] = [x / sum(n) for x in n]
T = {}; lab = collections.Counter()
for pid, d in cand.items():
    rows = []
    for fam, c in d.items():
        k = "|".join(PB.key(c["claim"])); b = BASE.get(k, [1 / 3] * 3); v = verdict(c); sc = S.scale_of(c["claim"]); p = c["p"]; lab[str(v)] += 1
        r = (SC.brier(b, v) - SC.brier(p, v)) if v in (0, 1, 2) else 0.0
        rows.append(dict(family=fam, text=cand_txt(c["claim"]), key=k, p=[round(x, 4) for x in p], z=round(abs(c["d"] / c["se"]), 3), score=round(pdec(c["d"], c["se"], sc) * sum((a - q) ** 2 for a, q in zip(p, b)), 4),
                         v=v, r=round(r, 4), conf=int(v in (0, 1) and max(range(3), key=lambda i: p[i]) == v), claim=c["claim"]))
    T[pid] = dict(kind=E.PROB[pid]["kind"], entity=E.PROB[pid]["entity"], cluster=E.CLUSTER[pid], split=next(s for s in ("train", "val", "test", "test2") if pid in E.PIDS[s]), cands=rows)
E.save(T, OUT + "table.json"); E.save(BASE, OUT + "base_prior.json")
print("verdict labels:", dict(lab)); print("candidates per problem: min", min(len(x["cands"]) for x in T.values()), "median", sorted(len(x["cands"]) for x in T.values())[len(T) // 2], "max", max(len(x["cands"]) for x in T.values()))
print("by split:", {s: (sum(1 for x in T.values() if x["split"] == s), sum(len(x["cands"]) for x in T.values() if x["split"] == s)) for s in ("train", "val", "test", "test2")})
