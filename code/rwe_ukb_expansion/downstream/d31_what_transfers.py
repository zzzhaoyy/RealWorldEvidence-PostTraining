#!/usr/bin/env python3
"""Which questions about UNSEEN entities does training get right? (2026-12-03)
For every directional test question (forced choice between the two named options, chance 50) three properties are computed WITHOUT the trained model:
  latent   the untrained model's letter margin with its group preference removed: margins are oriented to the group key (d25 groups: one-entity form = same family
           and two targets; two-entity form = same family and two entities), the mean margin of all test questions of that group (directional and 'no clear
           difference', no answers used) is subtracted, and the result is oriented to the true answer. latent > 0: the untrained model ranks this entity on
           the right side of its own group average. Groups with one question get no value.
  rule     whether the entity-blind target rule of d23/d24 (median |effect| over TRAINING entities) is right (one-entity form only).
  gap      size of the true difference: | |effect a| - |effect b| | of the pooled held-out estimates, in thirds within each family.
Answers after training: mean of SFT seeds 0 and 1 (and other-cohort-only models). Tables: accuracy before -> after by latent sign x rule, by gap third;
logistic regression of 'right after training' on latent sign, rule, gap third and family. Aggregates only.
Usage: python d31_what_transfers.py  ->  out/what_transfers.txt / .json"""
import json, os, collections, numpy as np
import d25_within_pair as P
H = P.H; D = "/path/to/workspace/CVD_ModelBased/discovery/"
SRC = {}
for f in ("out/rl/judge_questions.json", "out/rl/judge_questions_x.json", "out/mimic/questions.json"):
    for q in json.load(open(D + f)): SRC[q["qid"]] = q
def src(x): return SRC[x["id"].split("|", 3)[3]]
S = json.load(open(H + "suite.json")); SETN = {"UKB one-entity": "ukb_test_within", "UKB two-entity": "ukb_test_cross", "MIMIC one-entity": "mimic_test_within", "MIMIC two-entity": "mimic_test_cross"}
# entity-blind target rule (same as d24)
T2 = json.load(open(D + "out/rl/table2.json")); MG = json.load(open(D + "out/mimic/grid.json")); MS = json.load(open(D + "out/mimic/split.json")); _t = collections.defaultdict(list)
for p, v in T2.items():
    if v["split"] == "train":
        for c in v["cands"]: _t[("ukb", c["fam"], c["target"])].append(abs(c["d"]))
for f in MG:
    for e in MG[f]:
        if MS.get(e, {}).get("split") == "train":
            for g, c in MG[f][e].items():
                if isinstance(c, dict) and c.get("D"): _t[("mimic", f, g)].append(abs(c["D"][0]))
TYP = {k: float(np.median(v)) for k, v in _t.items() if len(v) >= (1 if k[0] == "ukb" else 3)}
def rule(x, co):
    m = x["meta"]
    if "pid_b" in m: return None
    c = "ukb" if co.startswith("UKB") else "mimic"; a, b = TYP.get((c, m["family"], m["a"])), TYP.get((c, m["family"], m["b"]))
    return None if a is None or b is None or a == b else bool((0 if a > b else 1) == x["gold"])
def keyfirst(x): m = x["meta"]; first = str(m["pid"]) if "pid_b" in m else str(m["a"]); return first == P.key(x)[1]
def margins(run):
    d = json.load(open(H + f"out/{run}.json")); return {i: v[0] - v[1] for i, v in zip(d["ids"], d["s0"])}
MB = margins("base"); RUNS_AFTER = {"SFT (2 seeds)": ["sft_s0", "sft_s1"], "UKB questions only": ["ukb_only"], "MIMIC questions only": ["mimic_only"]}
def fc(run, co): return P.one(run, co)
J = {}; lines = []
def L(s=""): print(s, flush=True); lines.append(s)
for co, sname in SETN.items():
    Q = P.DATA[co]["Q"]; allq = [x for x in S if x["set"] == sname]
    gm = collections.defaultdict(list)
    for x in allq: gm[P.key(x)].append(MB[x["id"]] * (1 if keyfirst(x) else -1))
    lat = []
    for x in Q:
        g = gm[P.key(x)]
        if len(g) < 2: lat.append(np.nan); continue
        c = MB[x["id"]] * (1 if keyfirst(x) else -1) - np.mean(g); gold_first = P.win(x) == P.key(x)[1]; lat.append(c if gold_first else -c)
    lat = np.array(lat); ru = [rule(x, co) for x in Q]
    gap = np.array([abs(abs(src(x)["eff"][0]) - abs(src(x)["eff"][1])) if src(x).get("eff") else np.nan for x in Q]); fam = [x["meta"]["family"] for x in Q]
    third = np.full(len(Q), -1)
    for f in set(fam):
        ix = [i for i in range(len(Q)) if fam[i] == f and not np.isnan(gap[i])]
        if len(ix) >= 6: q1, q2 = np.quantile(gap[ix], [1 / 3, 2 / 3]); third[ix] = [0 if gap[i] <= q1 else 1 if gap[i] <= q2 else 2 for i in ix]
    vb = fc("base", co); J[co] = dict(n=len(Q), latent_known=int((~np.isnan(lat)).sum()), tables={})
    L(f"\n=== {co}: {len(Q)} directional questions; latent defined for {int((~np.isnan(lat)).sum())}; untrained forced choice {100 * vb.mean():.1f}")
    for lab, runs in RUNS_AFTER.items():
        if not all(P.runs_of(r, co) for r in runs): continue
        va = np.mean([fc(r, co) for r in runs], axis=0); T = {}
        L(f"  after: {lab}  (overall {100 * vb.mean():.1f} -> {100 * va.mean():.1f})")
        L(f"    {'latent':>10s} {'rule':>6s} {'n':>5s}   before  after   gain")
        for ls, lname in ((1, "right"), (0, "wrong")):
            for rv, rname in ((True, "right"), (False, "wrong"), (None, "n/a")):
                ix = [i for i in range(len(Q)) if not np.isnan(lat[i]) and (lat[i] > 0) == bool(ls) and ru[i] == rv]
                if len(ix) < 10: continue
                b, a = 100 * vb[ix].mean(), 100 * va[ix].mean(); T[f"latent_{lname}|rule_{rname}"] = dict(n=len(ix), before=b, after=a); L(f"    {lname:>10s} {rname:>6s} {len(ix):5d}   {b:6.1f} {a:6.1f} {a - b:+6.1f}")
        for ls, lname in ((1, "right"), (0, "wrong")):
            ix = [i for i in range(len(Q)) if not np.isnan(lat[i]) and (lat[i] > 0) == bool(ls)]; b, a = 100 * vb[ix].mean(), 100 * va[ix].mean(); T[f"latent_{lname}"] = dict(n=len(ix), before=b, after=a)
            L(f"    latent {lname:5s} (all) n {len(ix):5d}   {b:6.1f} -> {a:6.1f}  ({a - b:+.1f})")
        for t in range(3):
            ix = np.where(third == t)[0]
            if len(ix): b, a = 100 * vb[ix].mean(), 100 * va[ix].mean(); T[f"gap_{t}"] = dict(n=len(ix), before=b, after=a); L(f"    true difference {['small', 'middle', 'large'][t]:6s} third n {len(ix):5d}   {b:6.1f} -> {a:6.1f}  ({a - b:+.1f})")
        # logistic regression: right after training ~ latent sign + rule + gap third + family (questions with all values)
        try:
            from sklearn.linear_model import LogisticRegression
            ix = [i for i in range(len(Q)) if not np.isnan(lat[i]) and third[i] >= 0]
            fams = sorted(set(fam[i] for i in ix)); rr = [ru[i] for i in ix]
            X = np.array([[float(lat[i] > 0), float(ru[i] is True), float(ru[i] is False), float(third[i] == 1), float(third[i] == 2)] + [float(fam[i] == f) for f in fams[1:]] for i in ix])
            yv = (va[ix] >= 0.5).astype(int)
            if len(set(yv)) == 2:
                clf = LogisticRegression(C=1e4, max_iter=2000).fit(X, yv); co_ = clf.coef_[0]; T["logit"] = dict(n=len(ix), latent_right=float(co_[0]), rule_right=float(co_[1]), rule_wrong=float(co_[2]), gap_mid=float(co_[3]), gap_large=float(co_[4]))
                L(f"    logistic (n {len(ix)}; log-odds): latent right {co_[0]:+.2f} | rule right {co_[1]:+.2f} rule wrong {co_[2]:+.2f} (vs n/a) | gap middle {co_[3]:+.2f} large {co_[4]:+.2f} (vs small) | + family")
        except Exception as e: L(f"    logistic failed: {e}")
        J[co]["tables"][lab] = T
json.dump(J, open(H + "out/what_transfers.json", "w"), indent=1); open(H + "out/what_transfers.txt", "w").write("\n".join(lines) + "\n")
