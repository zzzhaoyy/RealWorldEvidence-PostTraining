#!/usr/bin/env python3
"""MATCH questions: what a model COULD score if it combined its own single-fact answers without error ('decomposed'), next to what it scores when asked the whole
question directly ('direct', from downstream/out/match_<name>.json when present).
Decomposed: for every candidate and every finding, take the model's own answer to the single-effect question (downstream/out/eff_<name>.json); the candidate that agrees
with most findings wins (ties share the credit). The gap decomposed - direct is the room for a better PROCEDURE at fixed knowledge.
Usage: python k20_decomposed.py [test|val]"""
import json, os, sys, collections, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; DS = HERE + "../downstream/"; SP = sys.argv[1] if len(sys.argv) > 1 else "test"
Q = [x for x in json.load(open(HERE + "match_suite.json")) if x["set"] == "match_" + SP]
NAME = [("base", "untrained 7B"), ("sft_s0", "SFT 9.6k comparisons"), ("sft_all", "SFT 19.6k comparisons"), ("div_F_WX", "1,800 comparison q"), ("div_F_WXE", "600 W + 600 X + 600 single-effect"), ("div_F_E", "1,709 single-effect q"), ("sft_alld", "SFT on every design (15.1k)"), ("base14", "untrained 14B"), ("sft14", "SFT 9.6k, 14B")]
def cells(v, key): return {k: 100 * float(np.mean([a for a, x in zip(v, Q) if key(x) == k])) for k in sorted({key(x) for x in Q})}
print(f"MATCH questions, {SP} conditions (unseen in training): {len(Q)} questions; chance = 1 / candidates")
print(f"  {'':38s}{'mode':>11s}{'all':>7s} | by candidates: " + "".join(f"{m:>7d}" for m in (2, 3, 4, 6)) + " | by findings: " + "".join(f"{c:>7d}" for c in (1, 2, 3, 4)) + " | steps <=4  6-9  12-24")
print(f"  {'chance':38s}{'':>11s}{100 * np.mean([1 / x['meta']['m'] for x in Q]):7.1f} | " + " " * 15 + "".join(f"{100 / m:7.1f}" for m in (2, 3, 4, 6)))
def line(lab, mode, v):
    bm = cells(v, lambda x: x["meta"]["m"]); bc = cells(v, lambda x: x["meta"]["c"]); st = lambda lo, hi: 100 * np.mean([a for a, x in zip(v, Q) if lo <= x["meta"]["steps"] <= hi])
    print(f"  {lab:38s}{mode:>11s}{100 * np.mean(v):7.1f} | " + " " * 15 + "".join(f"{bm[m]:7.1f}" for m in (2, 3, 4, 6)) + " |              " + "".join(f"{bc[c]:7.1f}" for c in (1, 2, 3, 4)) + f" | {st(1, 4):6.1f}{st(6, 9):6.1f}{st(12, 24):6.1f}")
for a, lab in NAME:
    fe = DS + f"out/eff_{a}.json"; fm = DS + f"out/match_{a}.json"
    if os.path.exists(fm):
        d = json.load(open(fm)); P = dict(zip(d["ids"], d["pred"])); line(lab, "direct", [float(P[x["id"]] == x["gold"]) for x in Q])
    if os.path.exists(fe):
        d = json.load(open(fe)); E = dict(zip(d["ids"], d["pred"])); v = []; fact = []
        for x in Q:
            sc = []
            for p, tr in zip(x["meta"]["cand"], x["meta"]["truth"]):
                ans = [E.get(f"ukb|{SP}|eff|E|{p}|{k[0]}|{k[1]}") for k in x["meta"]["clues"]]; sc.append(sum(a_ == k[2] for a_, k in zip(ans, x["meta"]["clues"]))); fact += [a_ == t for a_, t in zip(ans, tr)]
            best = [i for i, s in enumerate(sc) if s == max(sc)]; v.append((x["gold"] in best) / len(best))
        line(lab, "decomposed", v)
        S0 = dict(zip(d["ids"], d["s0"])); vs = []
        for x in Q:
            sc = []
            for p in x["meta"]["cand"]:
                t = 0.0
                for k in x["meta"]["clues"]:
                    s_ = np.array(S0[f"ukb|{SP}|eff|E|{p}|{k[0]}|{k[1]}"][:3]); t += float(s_[k[2]] - np.log(np.exp(s_ - s_.max()).sum()) - s_.max())
                sc.append(t)
            vs.append(float(int(np.argmax(sc)) == x["gold"]))
        line(lab, "decomp.soft", vs); print(f"  {'':38s}   (its single-fact accuracy on the facts these questions need: {100 * np.mean(fact):.1f}%)")
