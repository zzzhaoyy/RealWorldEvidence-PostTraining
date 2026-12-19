#!/usr/bin/env python3
"""External cohort, drug endpoints, step 3 (2026-12-17): report of the public FinnGen drug bank (e35_finngen_drug_bank.py, suite_find.json). Same scores as
e32_external_report.py: forced choice (chance 50, with the leave-one-out entity-blind rule as reference), pair-balanced (d25; blind semantic rules = 50), rank.
Reads out/find_<run>.json (d10_eval.py --suite suite_find.json). A run written as 'a+b' is the per-question mean of runs a and b (seed set).
Evaluation fixed in the docstring of e35 before any model saw a question: primary = pair-balanced forced choice on find_within, UKB+MIMIC seed set
(ukbmimic_s0+ukbmimic_s1) minus the untrained model, interval over drug clusters. Everything else is secondary.
Usage: python e36_finngen_drug_report.py [--ref base] [runs...]  ->  out/external_find.txt / .json"""
import json, sys, os, math, collections, numpy as np
import d25_within_pair as P
H = P.H; P.S.extend(json.load(open(H + "suite_find.json")))
P.DATA["FIND one medication"] = P.build("find_within"); P.DATA["FIND one later diagnosis"] = P.build("find_cross"); SETS = ["FIND one medication", "FIND one later diagnosis"]
A = sys.argv[1:]; REF = "base"
if A[:1] == ["--ref"]: REF = A[1]; A = A[2:]
RUNS = A or ["base", "ukbmimic_s0+ukbmimic_s1", "ukbmimic_s0", "ukbmimic_s1", "joint_s0", "alld", "pool", "perm"]
def orient(x): m = x["meta"]; first = str(m["pid"]) if "pid_b" in m else str(m["a"]); return 1.0 if first == P.key(x)[1] else -1.0
def sides(co): Q = P.DATA[co]["Q"]; return [(a, b) if P.win(Q[a[0]]) == k[1] else (b, a) for k, (a, b) in P.DATA[co]["G"].items()]
_d = {}
def load(r):
    if r not in _d:
        d = json.load(open(H + f"out/find_{r}.json")); s1 = d.get("s1", {})
        _d[r] = ({i: (s[0] - s[1]) + ((s1[i][0] - s1[i][1]) if i in s1 else 0.0) for i, s in zip(d["ids"], d["s0"])}, dict(zip(d["ids"], d["pred"])))
    return _d[r]
def parts(r): return r.split("+")
def have(r): return all(os.path.exists(H + f"out/find_{p}.json") for p in parts(r))
def fc(r, co): return np.mean([[float((0 if load(p)[0][x["id"]] > 0 else 1) == x["gold"]) for x in P.DATA[co]["Q"]] for p in parts(r)], axis=0)
def margin(r, co): return np.mean([[load(p)[0][x["id"]] * orient(x) for x in P.DATA[co]["Q"]] for p in parts(r)], axis=0)
def says_none(r, co): return 100 * np.mean([[load(p)[1][x["id"]] == 2 for x in P.DATA[co]["Q"]] for p in parts(r)])
def rank(m, co, w=None):
    num = den = 0.0
    for a, b in sides(co):
        wa = np.ones(len(a)) if w is None else w[a]; wb = np.ones(len(b)) if w is None else w[b]
        if wa.sum() == 0 or wb.sum() == 0: continue
        ma, mb = m[a][:, None], m[b][None, :]; n = min(wa.sum(), wb.sum()); num += n * (wa[:, None] * wb[None, :] * ((ma > mb) + 0.5 * (ma == mb))).sum() / (wa.sum() * wb.sum()); den += n
    return 100 * num / den if den else float("nan")
def rule(co):
    Q = P.DATA[co]["Q"]; vals = collections.defaultdict(list)
    for i, x in enumerate(Q):
        for e, h in zip((x["meta"]["a"], x["meta"]["b"]), x["meta"]["hr"]): vals[e].append((i, abs(math.log(h))))
    out = []
    for i, x in enumerate(Q):
        ma = [v for j, v in vals[x["meta"]["a"]] if j != i]; mb = [v for j, v in vals[x["meta"]["b"]] if j != i]
        if not ma or not mb: out.append(0.5); continue
        a, b = np.median(ma), np.median(mb); out.append(0.5 if a == b else float((0 if a > b else 1) == x["gold"]))
    return np.array(out)
W = {co: list(P.weights(co)) for co in SETS}
def boot(co, f): v = [f(w) for w in W[co]]; return [float(f(None)), float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
J = dict(ref=REF, sets={co: dict(questions=len(P.DATA[co]["Q"]), mixed_groups=len(P.DATA[co]["G"]), mixed_questions=P.DATA[co]["nq"], clusters=P.DATA[co]["nc"]) for co in SETS}, runs={}, diff={}); lines = []
def L(s=""): print(s, flush=True); lines.append(s)
for co in SETS:
    G = P.DATA[co]["G"]; rr = rule(co); J["runs"][f"{co}|rule"] = dict(fc=100 * rr.mean())
    L(f"\n{co}: {len(P.DATA[co]['Q'])} directional questions, {len(G)} mixed groups ({P.DATA[co]['nq']} questions), {P.DATA[co]['nc']} entity clusters")
    L(f"  {'entity-blind rule (leave-one-out)':36s} forced choice {100 * rr.mean():5.1f}   pair-balanced 50 / rank 50 by construction")
    for r in RUNS:
        if not have(r): continue
        v = fc(r, co); m = margin(r, co); J["runs"][f"{co}|{r}"] = dict(fc=100 * v.mean(), bal=P.bal(v, G), rank=rank(m, co), says_none=says_none(r, co))
        L(f"  {r:36s} forced choice {100 * v.mean():5.1f}   pair-balanced {P.bal(v, G):5.1f}   rank {rank(m, co):5.1f}   says 'none' {says_none(r, co):4.1f}%")
    if have(REF):
        vb, mb = fc(REF, co), margin(REF, co)
        for r in RUNS:
            if r == REF or not have(r): continue
            v, m = fc(r, co), margin(r, co)
            d1 = boot(co, lambda w: (100 * (v * (1 if w is None else w)).sum() / (len(v) if w is None else w.sum())) - (100 * (vb * (1 if w is None else w)).sum() / (len(vb) if w is None else w.sum())))
            d2 = boot(co, lambda w: P.bal(v, G, w) - P.bal(vb, G, w)); d3 = boot(co, lambda w: rank(m, co, w) - rank(mb, co, w))
            J["diff"][f"{co}|{r}-{REF}"] = dict(fc=d1, bal=d2, rank=d3)
            L(f"    {r:26s} minus {REF}: forced choice {d1[0]:+5.1f} [{d1[1]:+.1f}, {d1[2]:+.1f}]  pair-balanced {d2[0]:+5.1f} [{d2[1]:+.1f}, {d2[2]:+.1f}]  rank {d3[0]:+5.1f} [{d3[1]:+.1f}, {d3[2]:+.1f}]")
sfx = "" if REF == "base" else f"_vs_{REF}"
json.dump(J, open(H + f"out/external_find{sfx}.json", "w"), indent=1); open(H + f"out/external_find{sfx}.txt", "w").write("\n".join(lines) + "\n")
