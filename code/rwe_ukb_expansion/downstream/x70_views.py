#!/usr/bin/env python3
"""Two views of the same comparison question on unseen entities: the LETTER view (the model is asked the comparison; downstream/out/<letter>.json) and the NUMBER view
(the model is asked the two numbers and the larger absolute value wins; graded/out/<number>.json). Reports each view, how often they agree, accuracy when they agree /
disagree, the equal-weight combination of the two standardised margins and the ceiling 'either right'. Forced choice on questions whose true answer is a direction;
families C2D / C2B / B2C / R2B; intervals by bootstrap over clusters of related entities. The two files may come from one model (self-ensemble) or from two.
Usage: python x70_views.py <letter name> <number name>"""
import json, sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; GZ = HERE + "../graded/"; sys.path.insert(0, GZ); import gcommon as C
SCALE = {"C2D": "ratio", "B2C": "ratio", "C2B": "sd", "R2B": "sd"}; la, na = sys.argv[1], sys.argv[2]
d = json.load(open(HERE + f"out/{la}.json")); LT = dict(zip(d["ids"], d["s0"])); NM = json.load(open(GZ + f"out/{na}.json"))
def boot(cl, v, n=3000):
    names = sorted({c for cs in cl for c in cs}); ix = {c: k for k, c in enumerate(names)}; M = np.full((len(cl), 2), len(names))
    for r, cs in enumerate(cl): M[r, :len(cs)] = [ix[c] for c in cs]
    rng = np.random.default_rng(0); out = []
    for _ in range(n):
        m = np.append(np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)), 1); w = m[M].prod(1).astype(float)
        if w.sum(): out.append((w * v).sum() / w.sum())
    return f"{100 * v.mean():+.1f} [{100 * np.percentile(out, 2.5):+.1f}, {100 * np.percentile(out, 97.5):+.1f}]"
print(f"letter view: {la} | number view: {na}   (unseen entities, forced choice, chance 50)")
for form in ("within", "cross"):
    D = [x for x in NM["derived"] if x["form"] == form]; ids = [f"ukb|test|{form}|{x['qid']}" for x in D]; g = np.array([x["gold"] for x in D]); cl = [[x["cluster"]] + ([x["cluster_b"]] if x.get("cluster_b") else []) for x in D]; R = NM["replies"]
    n_ = np.array([0.0 if (pa := C.parse_num(R.get("num|" + x["a"], ""), SCALE[x["fam"]])) is None or (pb := C.parse_num(R.get("num|" + x["b"], ""), SCALE[x["fam"]])) is None else (abs(pa) - abs(pb)) / C.TOL[x["fam"]] for x in D])
    l = np.array([LT[i][0] - LT[i][1] for i in ids]); acc = lambda m: np.where(m == 0, 0.5, ((m < 0).astype(int) == g).astype(float)); al, an = acc(l), acc(n_); agree = np.sign(l) == np.sign(n_); comb = acc(0.5 * l / l.std() + 0.5 * n_ / n_.std())
    print(f"  [{form}] n {len(D)} | letter {100 * al.mean():.1f} | number {100 * an.mean():.1f} | agree {100 * agree.mean():.1f}% -> right {100 * al[agree].mean():.1f}; disagree (n {int((~agree).sum())}): letter right {100 * al[~agree].mean():.1f} | combination {100 * comb.mean():.1f} = letter {boot(cl, comb - al)} = number {boot(cl, comb - an)} | either right {100 * np.maximum(al, an).mean():.1f}")
