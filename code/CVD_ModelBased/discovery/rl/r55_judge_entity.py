#!/usr/bin/env python3
"""Judgement task — where does the gain on unseen entities come from?  CPU only, reads saved predictions.
 (1) per test entity: entity-blind statistics, base model, trained model with the name hidden and shown;
 (2) can copying ONE training entity explain the trained model?  For every test entity the single training entity whose answers to the same (family, a, b) questions agree best with the truth, chosen in hindsight (an upper bound for "it resembles a training entity");
 (3) does the gain from the name go with what the untrained model already knows about the entity?
Usage: python rl/r55_judge_entity.py [split=test]  ->  out/rl/judge_entity_<split>.json"""
import sys, os, json, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import judgeenv as J
split = sys.argv[1] if len(sys.argv) > 1 else "test"; qs = J.questions(split); tr = J.questions("train"); T2 = json.load(open(J.OUT + "table2.json")); M = json.load(open(J.OUT + f"judge_mask_{split}.json"))
g = np.array([q["gold"] for q in qs]); typ = np.array(J.typical_baseline()(qs)); P = {k: np.array(v) for k, v in M.items()}; P["blind"] = typ
ent = np.array([q["pid"] for q in qs]); kind = np.array([q["kind"] for q in qs]); order = sorted(set(ent), key=lambda e: -(ent == e).sum())
acc = lambda k, m: 100 * (P[k][m] == g[m]).mean()
# (2) hindsight best single training entity
ans = collections.defaultdict(dict)                       # training entity -> {(fam, a, b): gold}
for q in tr:
    ans[q["pid"]][(q["fam"], q["a"], q["b"])] = q["gold"]; ans[q["pid"]][(q["fam"], q["b"], q["a"])] = {0: 1, 1: 0, 2: 2}[q["gold"]]
copy = np.array(typ); cover = np.zeros(len(qs), bool); best = {}
for e in order:
    ix = np.where(ent == e)[0]; top = (-1, None, None)
    for t, d in ans.items():
        if T2[t]["kind"] != T2[e]["kind"]: continue
        pr = np.array([d.get((qs[i]["fam"], qs[i]["a"], qs[i]["b"]), -9) for i in ix]); cv = pr != -9
        if cv.sum() < 10: continue
        filled = np.where(cv, pr, typ[ix]); a = (filled == g[ix]).mean()
        if a > top[0]: top = (a, t, (filled, cv))
    if top[1]: copy[ix] = top[2][0]; cover[ix] = top[2][1]; best[e] = (top[1], round(100 * top[0], 1), int(top[2][1].sum()))
P["copy_best_train_entity"] = copy
print(f"== {split}: {len(qs)} questions, {len(order)} entities")
print(f"{'entity':28s} {'n':>4s} {'blind':>6s} {'base':>6s} {'tr.hid':>6s} {'tr.name':>7s} {'name+':>6s} {'copy1':>6s}  best training entity to copy (pairs covered)")
rows = []
for e in order:
    m = ent == e; r = dict(entity=T2[e]["entity"], kind=T2[e]["kind"], n=int(m.sum()), blind=acc("blind", m), base=acc("base_named", m), base_hidden=acc("base_hidden", m), hid=acc("trained_hidden", m), named=acc("trained_named", m), copy=acc("copy_best_train_entity", m), best=best.get(e)); rows.append(r)
    print(f"{r['entity'][:28]:28s} {r['n']:4d} {r['blind']:6.1f} {r['base']:6.1f} {r['hid']:6.1f} {r['named']:7.1f} {r['named'] - r['hid']:+6.1f} {r['copy']:6.1f}  {T2[best[e][0]]['entity'] + ' (' + str(best[e][2]) + ')' if e in best else '-'}")
cl = np.array([q["cluster"] for q in qs]); keys = list(dict.fromkeys(cl)); ixc = {c: np.where(cl == c)[0] for c in keys}; rng = np.random.default_rng(0)
def ci(v):
    bs = [v[np.concatenate([ixc[keys[i]] for i in rng.integers(0, len(keys), len(keys))])].mean() for _ in range(2000)]; return 100 * v.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
print("\nall questions:")
for k in ("blind", "copy_best_train_entity", "base_hidden", "base_named", "trained_hidden", "trained_named"): print(f"   {k:24s} %.1f [%.1f, %.1f]" % ci((P[k] == g).astype(float)))
print("   trained named minus copy-one-training-entity (hindsight)  %+.1f [%+.1f, %+.1f]" % ci((P["trained_named"] == g).astype(float) - (copy == g)))
print("   on covered pairs only (n=%d): trained %.1f, copy %.1f" % (cover.sum(), acc("trained_named", cover), acc("copy_best_train_entity", cover)))
print("\nby kind of entity (n questions / entities):")
for k in ("cond", "gene", "drug"):
    m = kind == k; print(f"   {k:5s} {m.sum():5d}/{len(set(ent[m])):2d}  blind {acc('blind', m):5.1f}  base {acc('base_named', m):5.1f}  trained hidden {acc('trained_hidden', m):5.1f}  named {acc('trained_named', m):5.1f}  name adds {acc('trained_named', m) - acc('trained_hidden', m):+5.1f}  copy1 {acc('copy_best_train_entity', m):5.1f}")
print("\nby family:")
for f in sorted({q["fam"] for q in qs}):
    m = np.array([q["fam"] == f for q in qs]); print(f"   {f:4s} {m.sum():5d}  blind {acc('blind', m):5.1f}  base {acc('base_named', m):5.1f}  trained hidden {acc('trained_hidden', m):5.1f}  named {acc('trained_named', m):5.1f}  name adds {acc('trained_named', m) - acc('trained_hidden', m):+5.1f}")
# (3) entity level: gain from the name in the trained model vs in the untrained model
big = [r for r in rows if r["n"] >= 30]; x = np.array([r["base"] - r["base_hidden"] for r in big]); y = np.array([r["named"] - r["hid"] for r in big])
from scipy.stats import spearmanr
print(f"\nentities with >= 30 questions: {len(big)}; name adds (trained) median {np.median(y):+.1f}, positive in {(y > 0).sum()}/{len(y)}; Spearman with what the name adds in the untrained model: %.2f (p=%.2f)" % spearmanr(x, y))
x2 = np.array([r["base"] for r in big]); print("   Spearman of name-gain (trained) with untrained accuracy on the entity: %.2f (p=%.2f)" % spearmanr(x2, y))
# where the name changes the answer of the trained model: right->wrong vs wrong->right
a, b = P["trained_named"], P["trained_hidden"]; ch = a != b; print(f"\nname changes the trained model's answer in {100 * ch.mean():.1f}% of questions: of these, named right / hidden wrong {((a == g) & (b != g)).sum()}, named wrong / hidden right {((a != g) & (b == g)).sum()}, both wrong {((a != g) & (b != g) & ch).sum()}")
json.dump(dict(rows=rows, best=best), open(J.OUT + f"judge_entity_{split}.json", "w"), indent=0)
