#!/usr/bin/env python3
"""MIMIC-IV, step 9 — the report. No patient data (reads questions, the effect grid, saved predictions).
Reference lines without a language model
  commonest     the commonest answer of the training questions
  rarer         the option that fewer patients have (a ratio is usually further from 1 for a rarer condition)
  typical       the option that is usually 'stronger' whatever the anchor: its median |log ratio| in fold D over all OTHER conditions. Uses the data but nothing about the anchor of the question.
  fold D alone  what one third of the data supports at the 95% level for exactly this question (it answers 'no clear difference' whenever fold D is not significant)
  two D numbers the option whose fold-D ratio is further from 1, no test of significance: what a reader of the evidence sentences gets by comparing the two numbers (an evidence-sentence comparison reference, not a theoretical ceiling)
Intervals: 2,000 bootstrap draws over clusters of related conditions (a question with two option clusters is weighted by the product of their multiplicities).
Usage: python mimic/m40_report.py  ->  out/mimic/report.json, report.txt"""
import sys, os, json, collections, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); ROOT = os.path.dirname(HERE)
import menv as E
O = E.OUT; G = json.load(open(O + "grid.json")); SP = json.load(open(O + "split.json")); N = json.load(open(O + "nodes.json")); ARMS = ["base", "sft_qa", "ukb_sft", "joint", "cpt_train", "cptT_qa", "cpt_inj", "cptI_qa"]
LAB = dict(base="untrained", sft_qa="questions (MIMIC)", ukb_sft="questions (UK Biobank only)", joint="questions (both cohorts)", cpt_train="sentences, training conditions", cptT_qa="sentences (train) then questions", cpt_inj="sentences, train + TEST conditions", cptI_qa="sentences (train + TEST) then questions")
lines = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)
def load(name, split):
    f = O + f"order_{name}__{split}.json"
    if not os.path.exists(f): return None
    d = json.load(open(f)); return dict(zip(d["qids"], d["pred_free"]))
# ---------- reference answers
typ = {}
def typical(kind, node, role, skip):
    """median |log ratio| in D of a node as target (role 't') or as entity (role 'e') over the other conditions outside the clusters in `skip`"""
    k = (kind, node, role, tuple(sorted(skip)))
    if k not in typ:
        if role == "t": v = [abs(G[kind][e][node]["D"][0]) for e in G[kind] if node in G[kind][e] and "D" in G[kind][e][node] and SP[e]["cluster"] not in skip]
        else: v = [abs(c["D"][0]) for t, c in G[kind].get(node, {}).items() if "D" in c and (t not in SP or SP[t]["cluster"] not in skip)]
        typ[k] = float(np.median(v)) if v else 0.0
    return typ[k]
def ref_typical(q):
    a, b = (q["a"], q["b"]) if q["qid"].split("|")[1] == "W" else (q["pid"], q["pid_b"]); anchor = q["pid"] if q["qid"].split("|")[1] == "W" else q.get("target"); skip = {SP[anchor]["cluster"]} if anchor in SP else set()
    kind = "CRS" if q["fam"] == "MRT" else q["fam"]; role = "t" if q["qid"].split("|")[1] == "W" else "e"; return 0 if typical(kind, a, role, skip) >= typical(kind, b, role, skip) else 1
def ref_twoD(q):
    if q["qid"].split("|")[1] == "W": ca, cb = G[q["fam"]][q["pid"]][q["a"]], G[q["fam"]][q["pid"]][q["b"]]
    else: ca, cb = G[q["fam"]][q["pid"]][q["target"]], G[q["fam"]][q["pid_b"]][q["target"]]
    return 0 if abs(ca["D"][0]) >= abs(cb["D"][0]) else 1
def ref_rarer(q):
    a, b = (q["a"], q["b"]) if q["qid"].split("|")[1] == "W" else (q["pid"], q["pid_b"]); return 0 if N[a]["baseline_all"] <= N[b]["baseline_all"] else 1
tr = E.questions("train"); COMMON = collections.Counter(q["gold"] for q in tr).most_common(1)[0][0]
cl_ix = {c: i for i, c in enumerate(sorted({v["cluster"] for v in SP.values()}))}
def clusters(q):
    ns = [q["a"], q["b"]] if q["qid"].split("|")[1] == "W" else [q["pid"], q["pid_b"]]; return cl_ix[SP[ns[0]]["cluster"]], cl_ix[SP[ns[1]]["cluster"]]
def boot(qs, x, n=2000, seed=0):
    """mean of x and a 95% interval, resampling clusters of the two options"""
    x = np.asarray(x, float); c = np.array([clusters(q) for q in qs]); used = np.unique(c); rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        m = np.zeros(len(cl_ix)); d = rng.choice(used, len(used)); np.add.at(m, d, 1); w = m[c[:, 0]] * m[c[:, 1]]
        if w.sum() > 0: out.append((w * x).sum() / w.sum())
    return 100 * x.mean(), 100 * np.percentile(out, 2.5), 100 * np.percentile(out, 97.5)
def fmt(t): return f"{t[0]:5.1f} [{t[1]:.1f}, {t[2]:.1f}]"
R = {}
for split in ("test", "val", "seen"):
    for form in ("within", "cross"):
        qs = [q for q in E.questions(split) if q["form"] == form]; g = np.array([q["gold"] for q in qs]); key = f"{split}|{form}"; R[key] = dict(n=len(qs)); P(f"\n===== {split}, {form}: {len(qs)} questions, {len({q['pid'] for q in qs} | {q.get('pid_b', q['pid']) for q in qs})} conditions | gold a/b/none {np.bincount(g, minlength=3).tolist()} | kinds {dict(collections.Counter(q['fam'] for q in qs))}")
        refs = dict(commonest=np.full(len(qs), COMMON), rarer=np.array([ref_rarer(q) for q in qs]), typical=np.array([ref_typical(q) for q in qs]), fold_D_alone=np.array([q["oracle_D"] for q in qs]), two_D_numbers=np.array([ref_twoD(q) for q in qs]))
        for k, p in refs.items(): R[key][k] = boot(qs, p == g); P(f"  reference  {k:34s} {fmt(R[key][k])}")
        preds = {}
        for a in ARMS:
            d = load(a, split)
            if d is None: continue
            preds[a] = np.array([d[q["qid"]] for q in qs]); R[key][a] = boot(qs, preds[a] == g); fam = " ".join(f"{f} {100 * (preds[a] == g)[[q['fam'] == f for q in qs]].mean():.0f}" for f in sorted({q['fam'] for q in qs})); P(f"  model      {LAB[a]:34s} {fmt(R[key][a])} | {fam} | answers 'none' {100 * (preds[a] == 2).mean():.1f}%")
        for a, b in (("sft_qa", "base"), ("ukb_sft", "base"), ("joint", "sft_qa"), ("cpt_train", "base"), ("cptT_qa", "sft_qa"), ("cpt_inj", "cpt_train"), ("cptI_qa", "cptT_qa"), ("cptI_qa", "sft_qa")):
            if a in preds and b in preds: R[key][f"{a}-{b}"] = boot(qs, (preds[a] == g).astype(float) - (preds[b] == g)); P(f"  difference {LAB[a]} minus {LAB[b]}: {R[key][f'{a}-{b}'][0]:+.1f} [{R[key][f'{a}-{b}'][1]:+.1f}, {R[key][f'{a}-{b}'][2]:+.1f}]")
        if "sft_qa" in preds:
            d = (preds["sft_qa"] == g).astype(float) - (refs["typical"] == g); t = boot(qs, d); R[key]["sft_qa-typical"] = t; P(f"  difference questions (MIMIC) minus the 'typical' reference: {t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]")
            ag = refs["typical"] == g; P(f"  where the 'typical' reference is right ({int(ag.sum())} q): untrained {100 * (preds['base'] == g)[ag].mean():.1f} -> trained {100 * (preds['sft_qa'] == g)[ag].mean():.1f} | where it is wrong ({int((~ag).sum())} q): untrained {100 * (preds['base'] == g)[~ag].mean():.1f} -> trained {100 * (preds['sft_qa'] == g)[~ag].mean():.1f}" if "base" in preds else "")
# ---------- reversal groups
for split in ("rev_test", "rev_val"):
    qs = E.questions(split)
    if not qs: continue
    grp = collections.defaultdict(list)
    for i, q in enumerate(qs): grp[q["group"]].append(i)
    P(f"\n===== reversal groups, {split[4:]}: {len(qs)} questions in {len(grp)} groups (the same two options, the stronger one changes with the anchor). 'Both right' = a pair of questions with opposite answers, both answered correctly. Always the same option: 0%; a coin: 25%.")
    g = np.array([q["gold"] for q in qs]); R[split] = dict(groups=len(grp))
    def pair_score(ok, kind=None):
        keys = [k for k in grp if kind is None or k.split("|")[0] == kind]; v = []; c = []
        for k in keys:
            ix = grp[k]; z = [i for i in ix if g[i] == 0]; o = [i for i in ix if g[i] == 1]; v.append(np.mean([ok[i] and ok[j] for i in z for j in o])); c.append(clusters(qs[ix[0]]))
        v = np.array(v); c = np.array(c); used = np.unique(c); rng = np.random.default_rng(0); bs = []
        for _ in range(2000):
            m = np.zeros(len(cl_ix)); np.add.at(m, rng.choice(used, len(used)), 1); w = m[c[:, 0]] * m[c[:, 1]]
            if w.sum() > 0: bs.append((w * v).sum() / w.sum())
        return (100 * v.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)), len(keys), v, c
    refs = dict(typical=np.array([ref_typical(q) for q in qs]) == g, fold_D_alone=np.array([q["oracle_D"] for q in qs]) == g, two_D_numbers=np.array([ref_twoD(q) for q in qs]) == g)
    for kind in (None, "COM", "CRS"):
        P(f"  {'all kinds' if kind is None else kind}:")
        for k, ok in refs.items(): t, n, _, _ = pair_score(ok, kind); P(f"    reference  {k:34s} {fmt(t)} ({n} groups)")
        sc = {}
        for a in ARMS:
            d = load(a, split)
            if d is None: continue
            ok = np.array([d[q["qid"]] for q in qs]) == g; t, n, v, c = pair_score(ok, kind); sc[a] = v; R[split][f"{a}|{kind}"] = t; P(f"    model      {LAB[a]:34s} {fmt(t)} | single questions right {100 * ok[[kind is None or q['fam'] == kind for q in qs]].mean():.1f}")
        for a, b in (("sft_qa", "base"), ("ukb_sft", "base"), ("joint", "sft_qa"), ("cptI_qa", "cptT_qa")):
            if a in sc and b in sc:
                dv = sc[a] - sc[b]; used = np.unique(c); rng = np.random.default_rng(0); bs = []
                for _ in range(2000):
                    m = np.zeros(len(cl_ix)); np.add.at(m, rng.choice(used, len(used)), 1); w = m[c[:, 0]] * m[c[:, 1]]
                    if w.sum() > 0: bs.append((w * dv).sum() / w.sum())
                P(f"    difference {LAB[a]} minus {LAB[b]}: {100 * dv.mean():+.1f} [{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}]")
# ---------- a frontier model, closed-book, on a random sample of the test questions
ff = O + "frontier_opus.json"
if os.path.exists(ff):
    d = json.load(open(ff)); FP = dict(zip(d["keys"], d["pred"])); P("\n===== frontier model (claude-opus-5-5), closed-book, one call per question, on a random sample of the TEST questions; the other rows are the same questions")
    for form in ("within", "cross"):
        qs = [q for q in E.questions("test") if q["form"] == form and q["qid"] + "|" + form in FP]; g = np.array([q["gold"] for q in qs]); P(f"  {form}: {len(qs)} questions"); P(f"    {'Opus 5.5, untrained, closed-book':36s} {fmt(boot(qs, np.array([FP[q['qid'] + '|' + form] for q in qs]) == g))}")
        for a in ARMS:
            m = load(a, "test")
            if m: P(f"    {LAB[a]:36s} {fmt(boot(qs, np.array([m[q['qid']] for q in qs]) == g))}")
    qs = [q for q in E.questions("rev_test") if q["qid"] + "|rev" in FP]; g = np.array([q["gold"] for q in qs]); grp = collections.defaultdict(list)
    for i, q in enumerate(qs): grp[q["group"]].append(i)
    def both(ok): return 100 * np.mean([np.mean([ok[i] and ok[j] for i in ix if g[i] == 0 for j in ix if g[j] == 1]) for ix in grp.values()])
    P(f"  reversal: {len(grp)} groups, both right"); P(f"    {'Opus 5.5, untrained, closed-book':36s} {both(np.array([FP[q['qid'] + '|rev'] for q in qs]) == g):5.1f}")
    for a in ARMS:
        m = load(a, "rev_test")
        if m: P(f"    {LAB[a]:36s} {both(np.array([m[q['qid']] for q in qs]) == g):5.1f}")
# ---------- recall probe of the corpus
P("\n===== recall of the evidence sentences (400 disease-course effects each; the model continues the sentence and writes the ratio)")
for a in ARMS:
    f = O + f"probe_{a}.json"
    if os.path.exists(f):
        d = json.load(open(f)); P(f"  {LAB[a]:34s} " + " | ".join(f"{s} conditions: correlation with the corpus {d[s]['corr']:.2f}, same side of 1 {100 * d[s]['same_side']:.0f}% (share above 1 in the corpus {100 * d[s]['share_above_1']:.0f}%), parsed {d[s]['parsed']}/{d[s]['n']}" for s in ("train", "test")))
# ---------- the other direction: adapters on the UK Biobank test questions
sys.path.insert(0, os.path.join(ROOT, "kgx")); import kgenv as K
P("\n===== UK Biobank test questions (held out from UKB-only training; cross-cohort entity exposure is audited separately), position-free")
for kind in ("within", "cross"):
    qs = K.questions(kind, "test"); g = np.array([q["gold"] for q in qs]); cix = {c: i for i, c in enumerate(sorted({q["cluster"] for q in qs} | {q.get("cluster_b", q["cluster"]) for q in qs}))}; c = np.array([(cix[q["cluster"]], cix[q.get("cluster_b", q["cluster"])]) for q in qs]); used = np.unique(c)
    def ub(x):
        x = np.asarray(x, float); rng = np.random.default_rng(0); bs = []
        for _ in range(2000):
            m = np.zeros(len(cix)); np.add.at(m, rng.choice(used, len(used)), 1); w = m[c[:, 0]] * m[c[:, 1]]
            if w.sum() > 0: bs.append((w * x).sum() / w.sum())
        return 100 * x.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
    P(f"  {kind}: {len(qs)} questions | commonest answer {100 * max(np.bincount(g)) / len(g):.1f}"); pr = {}
    for name, lab in (("base", "untrained"), ("sft_none", "questions (UK Biobank)"), ("mimic_qa", "questions (MIMIC only)"), ("joint", "questions (both cohorts)")):
        f = K.OUT + f"order_{name}__{kind}__test.json"
        if not os.path.exists(f): continue
        d = json.load(open(f)); m = dict(zip(d["qids"], d["pred_free"])); pr[name] = np.array([m[q["qid"]] for q in qs]); dis = np.array([K.DOMAIN[q["fam"]] == "disease" for q in qs]); cd = np.array([q["fam"] == "C2D" for q in qs])
        P(f"    {lab:28s} {fmt(ub(pr[name] == g))} | disease course {100 * (pr[name] == g)[cd].mean():.1f} (n={int(cd.sum())}) | all disease families {100 * (pr[name] == g)[dis].mean():.1f} | genetics and drug {100 * (pr[name] == g)[~dis].mean():.1f} | answers 'none' {100 * (pr[name] == 2).mean():.1f}% (truth {100 * (g == 2).mean():.1f}%)")
    for a, b in (("mimic_qa", "base"), ("joint", "sft_none")):
        if a in pr and b in pr:
            t = ub((pr[a] == g).astype(float) - (pr[b] == g)); cd = np.array([q["fam"] == "C2D" for q in qs]); P(f"    difference {a} minus {b}: {t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}] | on disease course only {100 * ((pr[a] == g).astype(float) - (pr[b] == g))[cd].mean():+.1f}")
json.dump(R, open(O + "report.json", "w"), indent=1); open(O + "report.txt", "w").write("\n".join(lines))
