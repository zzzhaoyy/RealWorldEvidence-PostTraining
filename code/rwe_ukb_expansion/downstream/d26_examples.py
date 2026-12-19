#!/usr/bin/env python3
"""Concrete examples for the motivation: the same question about two UNSEEN entities with opposite true answers (2026-12-03).

A 'contrast pair' = two directional test questions of one mixed group of d25_within_pair.py (one-entity form: same family and same two targets, two test entities;
two-entity form: same family and same two entities, two targets) whose verified answers are opposite. A fixed semantic choice per group, independent of the varying
entity/target and displayed order, is right on exactly one question of every contrast pair, so 'both right' is 0%. This is not a bound on order-dependent blind
strategies; a coin gives 25% in forced choice.
Part A  share of contrast pairs with both answers right (mixed groups weighted by their smaller side, as in d25), untrained and trained, forced choice and the
        actual three-option answer; difference with entity clusters resampled.
Part B  pools in BOTH directions, three-option answers: gained = not both right before, both right after in BOTH seeds; lost = both right before, not both right
        after in at least one seed.
Part C  examples drawn by a fixed rule, not chosen by hand: the gained pool is shuffled with seed 0 and the first pair of each family is printed (and the first
        pair of the lost pool), with the cohort's numbers (pooled held-out estimates stored with the question), the answers of every model, and the training
        questions of the same pattern.
Aggregates and question text only; no patient data.
Usage: python d26_examples.py  ->  out/contrast_examples.json, prints the report"""
import json, sys, os, random, collections, itertools
import numpy as np
import d25_within_pair as P
H = P.H; D = "/path/to/workspace/CVD_ModelBased/discovery/"; B = os.path.dirname(os.path.dirname(H + "x")) + "/"
BASE, T0, T1 = "base", "sft_s0", "sft_s1"; EXTRA = ["mimic_only", "ukb_only"]; SETS = ["UKB one-entity", "UKB two-entity", "MIMIC one-entity", "MIMIC two-entity"]
SRC = {}
for f in ("out/rl/judge_questions.json", "out/rl/judge_questions_x.json", "out/mimic/questions.json"):
    for q in json.load(open(D + f)): SRC[q["qid"]] = q
SPN = json.load(open(D + "out/mimic/split.json"))
TRAIN = json.load(open(os.path.dirname(os.path.dirname(H)) + "/data/sft_joint.json"))
def src(x): return SRC[x["id"].split("|", 3)[3]]
def both(v, G, w=None):
    """share of contrast pairs with both answers right: per mixed group mean(v on side a) * mean(v on side b)"""
    num = den = 0.0
    for a, b in G.values():
        if w is None: sa, sb, n = v[a].mean(), v[b].mean(), min(len(a), len(b))
        else:
            wa, wb = w[a].sum(), w[b].sum()
            if wa == 0 or wb == 0: continue
            sa, sb, n = (v[a] * w[a]).sum() / wa, (v[b] * w[b]).sum() / wb, min(wa, wb)
        num += n * sa * sb; den += n
    return 100 * num / den if den else float("nan")
def ci(co, v, vb):
    G = P.DATA[co]["G"]; out = [both(v, G, w) - both(vb, G, w) for w in P.weights(co)]; return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))
J = dict(A={}, B={}, C={}); lines = []
def L(s=""): print(s, flush=True); lines.append(s)
L("A. Contrast pairs with BOTH answers right (%). Fixed semantic choice per group, independent of the varying entity/target and option order: 0. Coin between the two directions: 25.")
L(f"{'set':18s} {'groups':>6s} {'pairs':>7s} | forced choice: untrained   SFT s0   SFT s1   gain [95% interval]      | three options: untrained   SFT s0   SFT s1   gain [95% interval]")
for co in SETS:
    G = P.DATA[co]["G"]; npairs = sum(len(a) * len(b) for a, b in G.values()); row = f"{co:18s} {len(G):6d} {npairs:7d} |"; J["A"][co] = dict(groups=len(G), pairs=npairs)
    for tag, f in (("fc", P.one), ("three", P.one3)):
        vb, v0, v1 = f(BASE, co), f(T0, co), f(T1, co); b, s0, s1 = both(vb, G), both(v0, G), both(v1, G); lo, hi = ci(co, (v0 + v1) / 2 if False else v0, vb)
        J["A"][co][tag] = dict(base=b, s0=s0, s1=s1, gain=s0 - b, lo=lo, hi=hi); row += f"{'':15s}{b:9.1f} {s0:8.1f} {s1:8.1f}   {s0 - b:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]   |"
    L(row)
L("   (gain and interval: SFT seed 0 minus untrained, entity clusters resampled)")
L("\n   Cross-cohort: a model trained on the OTHER cohort only (no question of this cohort, none of its entities), forced choice / three options")
for co in SETS:
    a = "mimic_only" if co.startswith("UKB") else "ukb_only"; G = P.DATA[co]["G"]
    try: J["A"][co]["other_cohort"] = dict(arm=a, fc=both(P.one(a, co), G), three=both(P.one3(a, co), G)); L(f"   {co:18s} trained on {a.split('_')[0].upper():5s} only: {J['A'][co]['other_cohort']['fc']:5.1f} / {J['A'][co]['other_cohort']['three']:5.1f}   (untrained {J['A'][co]['fc']['base']:.1f} / {J['A'][co]['three']['base']:.1f})")
    except KeyError: L(f"   {co:18s} {a}: not evaluated on every question of this set")
def answers(a, co):
    d = P._cache3.get(a)
    if d is None: P.one3(a, co); d = P._cache3[a]
    return d
L("\nB. Pools in both directions, three-option answers (contrast pairs; 'after' needs both seeds)")
POOL = {}
for co in SETS:
    Q, G = P.DATA[co]["Q"], P.DATA[co]["G"]; vb, v0, v1 = P.one3(BASE, co), P.one3(T0, co), P.one3(T1, co); c = collections.Counter(); pool = collections.defaultdict(list)
    for k in sorted(G, key=str):
        a, b = G[k]
        for i, j in itertools.product(a, b):
            before = bool(vb[i] and vb[j]); after_all = bool(v0[i] and v0[j] and v1[i] and v1[j]); after_any_fail = not after_all
            s = "kept" if before and after_all else "gained" if (not before) and after_all else "lost" if before and after_any_fail else "never"
            c[s] += 1; pool[s].append((k, int(i), int(j)))
    q = collections.Counter();
    idx = sorted({int(i) for g in G.values() for side in g for i in side})
    for i in idx: q["wrong->right" if (not vb[i]) and v0[i] and v1[i] else "right->wrong" if vb[i] and not (v0[i] and v1[i]) else "same"] += 1
    POOL[co] = pool; J["B"][co] = dict(pairs=dict(c), questions=dict(q), n_questions=len(idx))
    L(f"   {co:18s} pairs: gained {c['gained']:5d}   lost {c['lost']:4d}   right before and after {c['kept']:5d}   not right after {c['never']:5d}   | single questions ({len(idx)}): wrong->right {q['wrong->right']}, right->wrong {q['right->wrong']}")
def pattern_ukb(x):
    """training questions of the same pattern: same family, same two targets, training entities (one-entity form)"""
    m = x["meta"]; out = collections.defaultdict(list)
    for r in TRAIN:
        if r["cohort"] != "ukb" or r["form"] != "within" or r["family"] != m["family"]: continue
        q = SRC[r["qid"]]
        if {q["a"], q["b"]} != {m["a"], m["b"]}: continue
        out["no clear difference" if q["gold"] == 2 else [q["a"], q["b"]][q["gold"]]].append(q["pid"].split("_", 1)[1])
    return {k: sorted(v) for k, v in out.items()}
def show(co, k, i, j, tag):
    Q = P.DATA[co]["Q"]; ex = dict(set=co, pool=tag, group=list(k), questions=[])
    for n in (i, j):
        x = Q[n]; s = src(x); opt = s["options"]; ans = {a: opt[answers(a, co)[x["id"]]] for a in [BASE, T0, T1] + [e for e in EXTRA if x["id"] in answers(e, co)]}
        cross = "pid_b" in s; idx = {a: int(answers(a, co)[x["id"]]) for a in ans}
        subj = (s["target"] if cross else s["pid"]); subj = SPN[subj]["name"] if co.startswith("MIMIC") and subj in SPN else (subj.split("_", 1)[1] if (not cross and not co.startswith("MIMIC")) else subj)
        ex["questions"].append(dict(id=x["id"], family=s["fam"], form="cross" if cross else "within", subject=subj, question=s["question"], options=opt, gold=opt[x["gold"]], gold_index=int(x["gold"]), eff=s["eff"], answers=ans, answer_index=idx))
        L(f"      Q: {s['question']}\n         options: {opt[0]} | {opt[1]} | no clear difference      cohort (pooled held-out estimates): {opt[0]} {s['eff'][0]:+.3f}, {opt[1]} {s['eff'][1]:+.3f}  ->  answer: {opt[x['gold']]}")
        L("         " + "; ".join(f"{a}: {v}{' (right)' if v == opt[x['gold']] else ' (WRONG)'}" for a, v in ans.items()))
    if co == "UKB one-entity":
        pt = pattern_ukb(Q[i]); ex["training_same_pattern"] = pt
        L("         training questions of the same pattern (same family, same two targets, other conditions): " + ("; ".join(f"{len(v)} answer '{t}' ({', '.join(v[:6])}{' ...' if len(v) > 6 else ''})" for t, v in pt.items()) or "none"))
    return ex
L("\nC. Examples by rule: pool shuffled with seed 0, the first pair of each family (gained), then the first pair of the lost pool")
for co in SETS:
    J["C"][co] = []
    for tag in ("gained", "lost"):
        pool = list(POOL[co][tag]); random.Random(0).shuffle(pool); seen = set(); L(f"\n   [{co} | {tag}: {len(pool)} pairs]")
        for k, i, j in pool:
            if k[0] in seen: continue
            seen.add(k[0]); L(f"    - family {k[0]}"); J["C"][co].append(show(co, k, i, j, tag))
            if tag == "lost": break
json.dump(J, open(H + "out/contrast_examples.json", "w"), indent=1)
