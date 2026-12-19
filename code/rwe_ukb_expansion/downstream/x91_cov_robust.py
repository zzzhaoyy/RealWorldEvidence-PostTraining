#!/usr/bin/env python3
"""Do the UK Biobank comparison verdicts depend on treating the two compared effects as independent? (audit D2, 2026-12-12)
dv_spec.differences gives the difference of two effects the standard error sqrt(se_A^2 + se_B^2) in each held-out region. The two effects are estimated in the
same region (two targets of one entity: the same people; two entities of one target: a shared reference group), so they are not independent, and the sign of
the covariance is not known (1,752 of the 6,703 test comparisons have component effects of opposite sign, where a positive covariance WIDENS the difference).
Whatever the correlation, SE(difference) <= se_A + se_B (Cauchy-Schwarz). This script repeats the verdict rule with that bound in each region:
  robust    the verdict is the same under the bound, i.e. it holds for every possible covariance
  fragile   under the bound the verdict becomes undecided ('amb'); the stored answer relies on the independence approximation
A direction cannot flip (the point estimates do not change); only decided -> undecided is possible.
Inputs: the cached per-region estimates of the judge (CVD_ModelBased/discovery/out/judge/H1|H2, estimate and SE per effect; aggregates) and the question files.
Then the stored model outputs are rescored on the robust questions only.
Usage: python x91_cov_robust.py -> out/cov_robust.json (counts, scores; per-question flags in out/cov_robust_flags.json)"""
import json, os, sys, math, hashlib, collections, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; ROOT = "/path/to/workspace/CVD_ModelBased/discovery/"; sys.path.insert(0, ROOT)
import dv_spec as S
OUT = ROOT + "out/rl/"; JDIR = ROOT + "out/judge/"; G = json.load(open(OUT + "grid.json"))
def held(fold, e):
    f = JDIR + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
    if not os.path.exists(f): return None
    x = json.load(open(f))["x"]; return tuple(x) if x else None
CL = {(pid, c["fam"], c["target"]): c["claim"]["E"] for pid in G for c in G[pid]}
def verdict(claim, per_fold, comb):
    """dv_spec.verdict for a contrast in exposure or outcome, with the SE of the per-region difference from comb(se_A, se_B)"""
    fs = sorted(per_fold); a = S.ivw([per_fold[f][0] for f in fs]); b = S.ivw([per_fold[f][1] for f in fs]); assert S.dims(claim) != ["population"]
    z = max(abs(a[0]) / a[1], abs(b[0]) / b[1]); sa, sb = S.sgn(a[0]), S.sgn(b[0])
    ds = {f: (sa * per_fold[f][0][0] - sb * per_fold[f][1][0], comb(per_fold[f][0][1], per_fold[f][1][1])) for f in fs}
    d, s = S.ivw(list(ds.values())); m = S.MARGIN[S.scale_of(claim)]
    if z < S.ZCLEAR: return "weak", sa != sb
    if abs(d) >= m and abs(d) / s >= S.ZMIN and all(S.sgn(x[0]) == S.sgn(d) for x in ds.values()): return (0 if d > 0 else 1), sa != sb
    if abs(d) + 1.96 * s <= m: return 2, sa != sb
    return "amb", sa != sb
FLAGS = {}; C = collections.Counter(); OPP = collections.Counter()
for form, fn in (("within", "judge_questions.json"), ("cross", "judge_questions_x.json")):
    for q in json.load(open(OUT + fn)):
        if form == "within": ea, eb = CL[(q["pid"], q["fam"], q["a"])], CL[(q["pid"], q["fam"], q["b"])]
        else: ea, eb = CL[(q["pid"], q["fam"], q["target"])], CL[(q["pid_b"], q["fam"], q["target"])]
        pf = {f: [held(f, ea), held(f, eb)] for f in ("H1", "H2")}; claim = dict(form="contrast", A=ea, B=eb)
        v0, opp = verdict(claim, pf, math.hypot); assert v0 == q["gold"], (q["qid"], v0, q["gold"])          # the stored answer is reproduced from the cached estimates
        v1, _ = verdict(claim, pf, lambda x, y: x + y); assert v1 in (v0, "amb"), (q["qid"], v0, v1)
        FLAGS[f"ukb|{q['split']}|{form}|{q['qid']}"] = v1 == v0
        C[(q["split"], form, "dir" if v0 != 2 else "none", v1 == v0)] += 1; OPP[(q["split"], form)] += opp
J = dict(rule="SE of the per-region difference replaced by se_A + se_B (upper bound for any covariance)", counts={}, opposite_sign_components={f"{s}|{f}": n for (s, f), n in OPP.items()}, scores={})
for sp in ("train", "val", "test"):
    for form in ("within", "cross"):
        for k in ("dir", "none"):
            r, fr = C[(sp, form, k, True)], C[(sp, form, k, False)]; J["counts"][f"{sp}|{form}|{k}"] = dict(n=r + fr, robust=r, fragile=fr, robust_pct=round(100 * r / max(1, r + fr), 1))
            print(f"{sp:5s} {form:6s} {k:4s} n {r + fr:5d} robust {r:5d} ({100 * r / max(1, r + fr):5.1f}%) fragile {fr}")
print("opposite-sign components:", J["opposite_sign_components"])
json.dump(FLAGS, open(H + "out/cov_robust_flags.json", "w"))
# ---- stored model outputs on the robust questions (test entities)
SU = [x for x in json.load(open(H + "suite.json")) if x["set"] in ("ukb_test_within", "ukb_test_cross")]; miss = [x["id"] for x in SU if x["id"] not in FLAGS]; assert not miss, miss[:3]
SETS = dict(base=["base"], sft=["sft_s0", "sft_s1"])
R = {r: json.load(open(H + f"out/{r}.json")) for v in SETS.values() for r in v}; SC = {r: dict(zip(d["ids"], d["s0"])) for r, d in R.items()}; PR = {r: dict(zip(d["ids"], d["pred"])) for r, d in R.items()}
for st in ("ukb_test_within", "ukb_test_cross"):
    for sub, f in (("all", lambda x: True), ("robust", lambda x: FLAGS[x["id"]]), ("fragile", lambda x: not FLAGS[x["id"]])):
        Q = [x for x in SU if x["set"] == st and f(x)]; D = [x for x in Q if x["gold"] != 2]; row = dict(n=len(Q), n_dir=len(D), none_share=round(100 * np.mean([x["gold"] == 2 for x in Q]), 1) if Q else None)
        for s, rs in SETS.items():
            row[s] = dict(forced_choice=round(100 * float(np.mean([[int(np.argmax(SC[r][x["id"]][:2])) == x["gold"] for x in D] for r in rs])), 2) if D else None,
                          three_option=round(100 * float(np.mean([[PR[r][x["id"]] == x["gold"] for x in Q] for r in rs])), 2) if Q else None)
        J["scores"][f"{st}|{sub}"] = row; print(st, sub, row)
json.dump(J, open(H + "out/cov_robust.json", "w"), indent=1)
