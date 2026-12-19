#!/usr/bin/env python3
"""Judgement task — an honest version of "the test entity simply resembles a training entity".
For every test entity its questions are split in two halves at random; the training entity (same kind) whose answers agree best with the truth on half 1 is chosen, and its answers are copied on half 2 (and the reverse).
This still uses the test entity's own held-out answers to pick the neighbour, which a closed-book model does not have, so it is an upper bound for the resemblance route, without the optimism of choosing and scoring on the same questions.
Also: the answer most common over the k nearest training entities, and the subset of questions where the entity-blind statistic is wrong.   CPU only.   Usage: python rl/r56_judge_neighbour.py [split=test]"""
import sys, os, json, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import judgeenv as J
split = sys.argv[1] if len(sys.argv) > 1 else "test"; qs = J.questions(split); tr = J.questions("train"); T2 = json.load(open(J.OUT + "table2.json")); M = json.load(open(J.OUT + f"judge_mask_{split}.json"))
g = np.array([q["gold"] for q in qs]); typ = np.array(J.typical_baseline()(qs)); ent = np.array([q["pid"] for q in qs]); named = np.array(M["trained_named"]); hid = np.array(M["trained_hidden"]); base = np.array(M["base_named"])
ans = collections.defaultdict(dict)
for q in tr:
    ans[q["pid"]][(q["fam"], q["a"], q["b"])] = q["gold"]; ans[q["pid"]][(q["fam"], q["b"], q["a"])] = {0: 1, 1: 0, 2: 2}[q["gold"]]
def run(seed, k=1):
    rng = np.random.default_rng(seed); out = np.array(typ); cov = np.zeros(len(qs), bool)
    for e in sorted(set(ent)):
        ix = np.where(ent == e)[0]; rng.shuffle(ix); halves = (ix[: len(ix) // 2], ix[len(ix) // 2:])
        for h in (0, 1):
            fit, ev = halves[h], halves[1 - h]; sc = []
            for t, d in ans.items():
                if T2[t]["kind"] != T2[e]["kind"]: continue
                pr = np.array([d.get((qs[i]["fam"], qs[i]["a"], qs[i]["b"]), -9) for i in fit]); cv = pr != -9
                if cv.sum() >= 5: sc.append(((pr[cv] == g[fit][cv]).mean(), cv.sum(), t))
            sc.sort(reverse=True)
            for i in ev:
                votes = [ans[t].get((qs[i]["fam"], qs[i]["a"], qs[i]["b"])) for _, _, t in sc[:k * 3]]; votes = [v for v in votes if v is not None][:k]
                if votes: out[i] = collections.Counter(votes).most_common(1)[0][0]; cov[i] = True
    return out, cov
cl = np.array([q["cluster"] for q in qs]); keys = list(dict.fromkeys(cl)); ixc = {c: np.where(cl == c)[0] for c in keys}
def ci(v, seed=0):
    rng = np.random.default_rng(seed); bs = [v[np.concatenate([ixc[keys[i]] for i in rng.integers(0, len(keys), len(keys))])].mean() for _ in range(2000)]; return 100 * v.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
print(f"== {split}: {len(qs)} questions | entity-blind {100 * (typ == g).mean():.1f}, trained hidden {100 * (hid == g).mean():.1f}, trained named {100 * (named == g).mean():.1f}")
for k in (1, 3):
    A, C, D, cv_tr, cv_cp = [], [], [], [], []
    for s in range(10):
        o, cov = run(s, k); A.append(100 * (o == g).mean()); C.append(100 * cov.mean()); D.append((named == g).astype(float) - (o == g)); cv_tr.append(100 * (named[cov] == g[cov]).mean()); cv_cp.append(100 * (o[cov] == g[cov]).mean())
    d = np.mean(D, 0); print(f"  copy the {k} best-matching training entit{'y' if k == 1 else 'ies'} (chosen on the other half; 10 random halvings): {np.mean(A):.1f} (range {min(A):.1f}-{max(A):.1f}); pairs covered {np.mean(C):.0f}%")
    print("     trained named minus this: %+.1f [%+.1f, %+.1f]" % ci(d), f"| on covered pairs: trained {np.mean(cv_tr):.1f} vs copy {np.mean(cv_cp):.1f}")
w = typ != g; print(f"\nquestions where the entity-blind statistic is WRONG (n={w.sum()}, {len(set(ent[w]))} entities): base {100 * (base[w] == g[w]).mean():.1f}, trained hidden {100 * (hid[w] == g[w]).mean():.1f}, trained named {100 * (named[w] == g[w]).mean():.1f}")
r = ~w; print(f"questions where it is RIGHT (n={r.sum()}): base {100 * (base[r] == g[r]).mean():.1f}, trained hidden {100 * (hid[r] == g[r]).mean():.1f}, trained named {100 * (named[r] == g[r]).mean():.1f}")
# knowledge the untrained model had and the trained model lost / gained, by gold type
for nm, m in (("gold is a named option", g != 2), ("gold is 'no clear difference'", g == 2)):
    print(f"{nm} (n={m.sum()}): base {100 * (base[m] == g[m]).mean():.1f} -> trained {100 * (named[m] == g[m]).mean():.1f} | base right & trained wrong {((base == g) & (named != g) & m).sum()}, base wrong & trained right {((base != g) & (named == g) & m).sum()}")
m = g != 2; bb = (base == g) & m; print(f"   of the {bb.sum()} directional questions the untrained model had right, the trained model keeps {100 * (named[bb] == g[bb]).mean():.1f}%")
pa = collections.Counter(int(x) for x in base); pt = collections.Counter(int(x) for x in named); print("answers given  base:", dict(pa), " trained:", dict(pt), " gold:", dict(collections.Counter(int(x) for x in g)))
