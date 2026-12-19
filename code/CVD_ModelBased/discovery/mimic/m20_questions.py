#!/usr/bin/env python3
"""MIMIC-IV, step 4 — closed-book comparison questions from the effect grid, same rule for the answer as in the UK Biobank experiment. No patient data (reads grid.json, split.json).

Forms
  within   one condition, two other conditions as options          COM "with which is it tied more strongly at the first encounter"   CRS "which new diagnosis follows it more strongly"
  cross    one outcome, two conditions as options                   CRS "after which of the two is a new diagnosis of t more (or less) frequent"   MRT "which of the two carries the larger one-year mortality ratio"
  rev      reversal groups (evaluation splits only): the same two options asked about different anchors / outcomes so that the stronger one changes
Answer (gold): the judge's rule of dv_spec on the two HELD-OUT folds H1 and H2: 'stronger' needs a difference of at least log 1.2 on the log-ratio scale, pooled |z| >= 3.5 and the same sign in both folds;
'no clear difference' needs the pooled difference with its 95% interval inside the margin; otherwise the pair is dropped. At least one of the two effects must itself be clear (|z| >= 4).
Strict split: every condition named in a question (anchor, outcome, both options) belongs to the SAME split, and the three never share a cluster. So an evaluation question names no condition that training ever named.
'seen' = 12% of the training-split questions, never trained on: questions about conditions the model has been trained on.
Usage: python mimic/m20_questions.py  ->  out/mimic/questions.json"""
import sys, os, json, math, random, collections, itertools
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import dv_spec as S
OUT = ROOT + "/out/mimic/"; G = json.load(open(OUT + "grid.json")); SP = json.load(open(OUT + "split.json")); M = S.MARGIN["logratio"]; NP = 40
nm = lambda n: SP[n]["name"]; cl = lambda n: SP[n]["cluster"]; sp = lambda n: SP[n]["split"]
def full(kind, e, t): c = G[kind].get(e, {}).get(t); return c if c and len(c) == 3 else None
def judge(ca, cb):
    """(verdict, pooled held-out log ratios, what fold D alone supports)"""
    a = S.ivw([ca["H1"], ca["H2"]]); b = S.ivw([cb["H1"], cb["H2"]]); sa, sb = S.sgn(a[0]), S.sgn(b[0]); ds = [(sa * ca[f][0] - sb * cb[f][0], math.hypot(ca[f][1], cb[f][1])) for f in ("H1", "H2")]; d, s = S.ivw(ds)
    dD = S.sgn(ca["D"][0]) * ca["D"][0] - S.sgn(cb["D"][0]) * cb["D"][0]; sD = math.hypot(ca["D"][1], cb["D"][1]); oD = 2 if abs(dD) / sD < 1.96 or abs(dD) < M else (0 if dD > 0 else 1)
    if max(abs(a[0]) / a[1], abs(b[0]) / b[1]) < S.ZCLEAR: v = "weak"
    elif abs(d) >= M and abs(d) / s >= S.ZMIN and all(S.sgn(x[0]) == S.sgn(d) for x in ds): v = 0 if d > 0 else 1
    elif abs(d) + 1.96 * s <= M: v = 2
    else: v = "amb"
    return v, [round(a[0], 4), round(b[0], 4)], oD
WQ = {"COM": lambda e: f"Comorbidity in hospital patients. Take adults at their first hospital encounter with a recorded diagnosis and compare those who have {e} recorded at that encounter with those who do not. Which of the two conditions below, recorded at the same encounter, is tied to it more strongly (age- and sex-standardised odds ratio further from 1)?",
      "CRS": lambda e: f"Disease course in hospital patients. Take adults with at least two hospital encounters and compare those who had {e} recorded at their first encounter with those who had not. For which NEW diagnosis at later encounters is the age- and sex-standardised rate ratio further from 1?"}
XQ = {"CRS": lambda t: f"Disease course in hospital patients. Take adults with at least two hospital encounters and consider NEW diagnoses of {t} at later encounters. For which of the two conditions recorded at the first encounter is the age- and sex-standardised rate ratio (patients with the condition versus patients without) further from 1?",
      "MRT": lambda t: "Mortality in hospital patients. Consider death within one year after an adult's first hospital encounter with a recorded diagnosis. For which of the two conditions recorded at that encounter is the age- and sex-standardised risk ratio of death (patients with the condition versus patients without) further from 1?"}
def wq(kind, e, a, b, v, eff, oD, form="within", grp=None): return dict(qid=f"M|W|{kind}|{e}|{a}|{b}", form=form, fam=kind, pid=e, cluster=cl(e), split=sp(e), a=a, b=b, question=WQ[kind](nm(e)), options=[nm(a), nm(b), "no clear difference"], gold=int(v), eff=eff, oracle_D=oD, group=grp)
def xq(kind, t, a, b, v, eff, oD, form="cross", grp=None): return dict(qid=f"M|X|{kind}|{t}|{a}|{b}", form=form, fam=kind, pid=a, pid_b=b, cluster=cl(a), cluster_b=cl(b), split=sp(a), target=t, question=XQ[kind](nm(t) if t in SP else t), options=[nm(a), nm(b), "no clear difference"], gold=int(v), eff=eff, oracle_D=oD, group=grp)
nodes = sorted(SP, key=float); drop = collections.Counter(); out = []
# ---- within
for kind in ("COM", "CRS"):
    for e in nodes:
        ts = [t for t in nodes if sp(t) == sp(e) and cl(t) != cl(e) and full(kind, e, t)]; pairs = [(a, b) for a, b in itertools.combinations(ts, 2) if cl(a) != cl(b)]; rnd = random.Random(f"W|{kind}|{e}"); rnd.shuffle(pairs); n = 0
        for a, b in pairs:
            if n >= NP: break
            if rnd.random() < 0.5: a, b = b, a
            v, eff, oD = judge(full(kind, e, a), full(kind, e, b))
            if v not in (0, 1, 2): drop[f"within {v}"] += 1; continue
            out.append(wq(kind, e, a, b, v, eff, oD)); n += 1
# ---- cross
CAPX = dict(train=60, val=60, test=60); CAPM = dict(train=700, val=250, test=500)
for kind in ("CRS", "MRT"):
    for s in ("train", "val", "test"):
        for t in ([n for n in nodes if sp(n) == s] if kind == "CRS" else ["death_1y"]):
            es = [e for e in nodes if sp(e) == s and (t == "death_1y" or cl(e) != cl(t)) and full(kind, e, t)]; pairs = [(a, b) for a, b in itertools.combinations(es, 2) if cl(a) != cl(b)]; rnd = random.Random(f"X|{kind}|{t}|{s}"); rnd.shuffle(pairs); n = 0
            for a, b in pairs:
                if n >= (CAPX[s] if kind == "CRS" else CAPM[s]): break
                if rnd.random() < 0.5: a, b = b, a
                v, eff, oD = judge(full(kind, a, t), full(kind, b, t))
                if v not in (0, 1, 2): drop[f"cross {v}"] += 1; continue
                out.append(xq(kind, t, a, b, v, eff, oD)); n += 1
rnd = random.Random(7)
for q in out:
    if q["split"] == "train" and rnd.random() < 0.12: q["split"] = "seen"
# ---- reversal groups in the evaluation splits: the same two options, different anchors, the stronger option changes (at most 2 anchors per direction)
rev = []
for s in ("val", "test"):
    ns = [n for n in nodes if sp(n) == s]
    for a, b in itertools.combinations(ns, 2):
        if cl(a) == cl(b): continue
        for kind, mk in (("CRS", "x"), ("COM", "w")):
            side = {0: [], 1: []}; anchors = [t for t in ns if cl(t) not in (cl(a), cl(b))]; random.Random(f"R|{kind}|{a}|{b}").shuffle(anchors)
            for t in anchors:
                ca, cb = (full(kind, a, t), full(kind, b, t)) if mk == "x" else (full(kind, t, a), full(kind, t, b))
                if not ca or not cb: continue
                v, eff, oD = judge(ca, cb)
                if v in (0, 1) and len(side[v]) < 2: side[v].append((t, v, eff, oD))
            if side[0] and side[1]:
                for t, v, eff, oD in side[0] + side[1]: rev.append((xq if mk == "x" else wq)(kind, t, a, b, v, eff, oD, form="rev", grp=f"{kind}|{a}|{b}"))
json.dump(out + rev, open(OUT + "questions.json", "w")); print("questions", len(out), "+ reversal", len(rev), "| dropped:", dict(drop))
for s in ("train", "seen", "val", "test"):
    for form in ("within", "cross"):
        qs = [q for q in out if q["split"] == s and q["form"] == form]; ents = {q["pid"] for q in qs} | {q.get("pid_b", q["pid"]) for q in qs}
        print(f"  {s:5s} {form:6s}: {len(qs):5d} q, {len(ents):3d} conditions | gold a/b/none {[sum(q['gold'] == k for q in qs) for k in (0, 1, 2)]} | by kind {dict(collections.Counter(q['fam'] for q in qs))}")
for s in ("val", "test"):
    qs = [q for q in rev if q["split"] == s]; print(f"  {s:5s} reversal: {len(qs)} q in {len({q['group'] for q in qs})} groups | by kind {dict(collections.Counter(q['fam'] for q in qs))} | option pairs {len({(q['group']) for q in qs})}")
names = {s: set() for s in ("train", "val", "test")}
for q in out + rev:
    s = "train" if q["split"] == "seen" else q["split"]
    for k in ("pid", "pid_b", "a", "b", "target"):
        if q.get(k) in SP: names[s].add(q[k])
print("conditions named in more than one split:", len((names["train"] & names["val"]) | (names["train"] & names["test"]) | (names["val"] & names["test"])))
q = next(x for x in out if x["split"] == "test" and x["fam"] == "CRS" and x["form"] == "within"); print(q["question"], q["options"], q["gold"], q["eff"])
