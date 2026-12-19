#!/usr/bin/env python3
"""Deeper questions, step 4 — the report on the effect-modification questions ("in which group of people is this effect stronger?"). CPU only; reads saved answers (position-free).
References without a language model, fitted on the training entities:
  commonest                 the most frequent answer
  modifier rule             the most frequent answer for this kind of effect and this pair of groups (e.g. "rate ratios: stronger under 60")
  modifier + target rule    the same, for this target as well when the training entities have at least 3 such questions
  lower-risk group          always the group with the lower baseline risk (women, under 60, non-smokers, no obesity, no diabetes)
  region D alone            what the queryable region itself supports (the ceiling that the data allow)
Usage: python subgroup/s40_report.py [split=test]  ->  screen + out/subgroup/report_<split>.json"""
import sys, os, json, math, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import subenv as E
sys.path.insert(0, E.ROOT); import dv_spec as S
split = sys.argv[1] if len(sys.argv) > 1 else "test"; qs = E.questions(split); tr = E.questions("train"); g = np.array([q["gold"] for q in qs]); fam = np.array([q["fam"] for q in qs]); mod = np.array([q["mod"] for q in qs]); strong = np.array([q["strong"] for q in qs]); R = {}
opt = lambda q, s: 2 if s == 2 else (s if q["first"] == 0 else 1 - s)            # 'which group is stronger' (0 higher-risk group, 1 lower-risk group, 2 none) -> option index of this question
GRP = {"disease course / profile / drug": ("C2D", "C2B", "R2B"), "risk factor": ("B2C",), "genetics": ("G2B", "G2D", "G2C")}; SCALE = {"C2D": "logratio", "B2C": "logratio", "G2D": "logratio", "G2C": "logratio", "C2B": "sd", "G2B": "sd", "R2B": "sd"}
def maj(key):
    c = collections.defaultdict(collections.Counter)
    for q in tr: c[key(q)][q["strong"]] += 1
    return c
c0 = collections.Counter(q["strong"] for q in tr).most_common(1)[0][0]; c1 = maj(lambda q: (q["fam"], q["mod"])); c2 = maj(lambda q: (q["fam"], q["mod"], q["target"]))
def rule1(q): c = c1.get((q["fam"], q["mod"])); return c.most_common(1)[0][0] if c else c0
def rule2(q): c = c2.get((q["fam"], q["mod"], q["target"])); return c.most_common(1)[0][0] if c and sum(c.values()) >= 3 else rule1(q)
def regionD(q):
    (a, sa), (b, sb) = q["effD"]; m = S.ivw([(a, sa), (b, sb)]); d = S.sgn(m[0]) * (a - b); s = math.hypot(sa, sb); return 2 if abs(d) / s < 1.96 or abs(d) < S.MARGIN[SCALE[q["fam"]]] else (0 if d > 0 else 1)
P = {"commonest answer": np.array([opt(q, c0) for q in qs]), "modifier rule": np.array([opt(q, rule1(q)) for q in qs]), "modifier + target rule": np.array([opt(q, rule2(q)) for q in qs]), "lower-risk group": np.array([opt(q, 1) for q in qs]), "region D alone": np.array([opt(q, regionD(q)) for q in qs])}
FORCED = {}
for lab, nm in (("untrained", "base"), ("trained before (never saw such questions)", "sft_none"), ("trained with such questions added", "sft_plus"), ("trained on such questions only", "sft_sub")):
    f = E.OUT + f"order_{nm}__{split}.json"
    if os.path.exists(f): o = json.load(open(f)); assert o["qids"] == [q["qid"] for q in qs]; P[lab] = np.array(o["pred_free"]); s0 = np.array(o["s_orig"]); s1 = np.array(o["s_swap"]); FORCED[lab] = ((s0[:, 1] + s1[:, 0]) > (s0[:, 0] + s1[:, 1])).astype(int)
cl = np.array([q["cluster"] for q in qs]); keys = sorted(set(cl)); ki = np.array([keys.index(c) for c in cl]); rng = np.random.default_rng(0); W = np.array([np.bincount(rng.integers(0, len(keys), len(keys)), minlength=len(keys))[ki] for _ in range(2000)], float)
def ci(v, m=None):
    m = np.ones(len(v), bool) if m is None else m
    if m.sum() == 0: return (float("nan"),) * 3
    w = W[:, m]; b = (w * v[m]).sum(1) / np.maximum(w.sum(1), 1e-9); return 100 * v[m].mean(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)
fmt = lambda t, sign=False: "   n/a" if np.isnan(t[0]) else (f"{t[0]:+5.1f} [{t[1]:+.1f}, {t[2]:+.1f}]" if sign else f"{t[0]:5.1f} [{t[1]:.1f}, {t[2]:.1f}]"); ok = lambda lab: (P[lab] == g).astype(float); gm = {k: np.isin(fam, v) for k, v in GRP.items()}
print(f"EFFECT-MODIFICATION QUESTIONS — {split}: {len(qs)} questions, {len(set(q['pid'] for q in qs))} unseen entities, {len(keys)} clusters | truth: a group is stronger {100 * (g != 2).mean():.1f}%, no clear difference {100 * (g == 2).mean():.1f}%")
print("   by family:", dict(collections.Counter(fam)), "| when a group is stronger it is the lower-risk group in", f"{100 * (strong[strong != 2] == 1).mean():.1f}%")
print(f"\n1. ACCURACY (%)\n   {'arm':44s} {'all':>19s} " + " ".join(f"{k[:22]:>22s}" for k in GRP) + "\n   " + " " * 64 + " ".join(f"{'n=' + str(int(m.sum())) + ', none ' + format(100 * (g[m] == 2).mean(), '.0f') + '%':>22s}" for m in gm.values())); R["accuracy"] = {}
for lab in P:
    a = ci(ok(lab)); R["accuracy"][lab] = dict(all=a, **{k: 100 * ok(lab)[m].mean() for k, m in gm.items()}); print(f"   {lab:44s} {fmt(a):>19s} " + " ".join(f"{100 * ok(lab)[m].mean():22.1f}" for m in gm.values()))
print("\n2. PAIRED CONTRASTS (percentage points)"); R["contrasts"] = {}
for nm, a, b in (("earlier training carried over to these questions", "trained before (never saw such questions)", "untrained"), ("training with such questions", "trained with such questions added", "untrained"), ("... against the modifier rule", "trained with such questions added", "modifier rule"), ("... against the modifier + target rule", "trained with such questions added", "modifier + target rule"),
                  ("do the simpler questions help the deeper ones", "trained with such questions added", "trained on such questions only"), ("trained on such questions only, against the modifier rule", "trained on such questions only", "modifier rule")):
    if a in P and b in P: d = ok(a) - ok(b); row = [ci(d)] + [ci(d, m) for m in gm.values()]; R["contrasts"][nm] = row; print(f"   {nm:56s} " + " ".join(f"{fmt(t, True):>22s}" for t in row))
print("\n3. KINDS OF ERROR.  A group is truly stronger: found / MISSED ('no clear difference') / wrong group.  No clear difference: right / FALSE ALARM.  Last column: forced choice between the two groups on the real differences."); d = g != 2; z = ~d; R["errors"] = {}
for name, m in [("all", np.ones(len(g), bool))] + list(gm.items()):
    dd = d & m; zz = z & m; print(f"   [{name}] real difference n={dd.sum()}, no difference n={zz.sum()}")
    for lab in P:
        p = P[lab]
        if dd.sum() == 0: continue
        row = dict(found=100 * (p[dd] == g[dd]).mean(), missed=100 * (p[dd] == 2).mean(), wrong=100 * ((p[dd] != g[dd]) & (p[dd] != 2)).mean(), right_null=100 * (p[zz] == 2).mean() if zz.sum() else float("nan"), forced=100 * (FORCED[lab][dd] == g[dd]).mean() if lab in FORCED else float("nan")); R["errors"][f"{name}|{lab}"] = row
        print(f"      {lab:44s} found {row['found']:5.1f}  MISSED {row['missed']:5.1f}  wrong {row['wrong']:5.1f} | right {row['right_null']:5.1f}  F.ALARM {100 - row['right_null']:5.1f} | forced {row['forced']:5.1f}")
print("\n4. WITH THE GENERAL RULE OR AGAINST IT.  Real differences only. 'With' = the lower-risk group is the stronger one (what the general rule says); 'against' = the higher-risk group is."); R["rule"] = {}
for name, m in (("with the rule", d & (strong == 1)), ("AGAINST the rule", d & (strong == 0))):
    print(f"   {name}: n={m.sum()} from {len(set(cl[m]))} clusters | " + ", ".join(f"{k} {int((m & (mod == k)).sum())}" for k in sorted(set(mod))))
    for lab in P:
        p = P[lab]; row = dict(found=100 * (p[m] == g[m]).mean(), missed=100 * (p[m] == 2).mean(), forced=100 * (FORCED[lab][m] == g[m]).mean() if lab in FORCED else float("nan")); R["rule"][f"{name}|{lab}"] = row; print(f"      {lab:44s} found {row['found']:5.1f}  missed {row['missed']:5.1f}  forced choice {row['forced']:5.1f}")
if "trained with such questions added" in P and "untrained" in P:
    m = d & (strong == 0); print("   against the rule, trained with such questions minus untrained (found):", fmt(ci(ok("trained with such questions added") - ok("untrained"), m), True), "| forced choice:", fmt(ci((FORCED["trained with such questions added"] == g).astype(float) - (FORCED["untrained"] == g), m), True))
print("\n5. BY PAIR OF GROUPS: accuracy untrained / trained before / trained with such questions / modifier rule; and how often the truth is 'lower-risk group stronger', 'higher-risk group stronger', 'none'")
for k in sorted(set(mod)):
    m = mod == k; print(f"   {k:9s} n={m.sum():4d} | " + " / ".join(f"{100 * ok(l)[m].mean():5.1f}" if l in P else "  n/a" for l in ("untrained", "trained before (never saw such questions)", "trained with such questions added", "modifier rule")) + f" | truth {100 * (strong[m] == 1).mean():.0f}% / {100 * (strong[m] == 0).mean():.0f}% / {100 * (strong[m] == 2).mean():.0f}%")
json.dump(R, open(E.OUT + f"report_{split}.json", "w"), indent=1, default=float)
