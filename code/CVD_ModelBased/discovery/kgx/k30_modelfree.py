#!/usr/bin/env python3
"""KG bridge — references that use NO language model, fitted on the strict training set and applied to unseen entities:
  commonest   the most frequent answer in training
  blind       statistics about the targets only (nothing about the entity)
  kgfeat      blind + the graph bridge between the entity and each option (gene association, shared genes, pathway overlap, shared phenotypes, curated links)
  kgkernel    blind + "transfer along the graph": the entity's effect on a target predicted from the verified effects of the TRAINING entities, weighted by graph similarity of the entities
  kgall       blind + both
kgkernel is also the definition of the "transfer answer" used later to ask whether a model was misled by related training entities.
Usage: python kgx/k30_modelfree.py   ->  out/kgx/pred_mf_<name>__mf__<set>__<split>.json"""
import sys, os, json, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import kgenv as K
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
SIM = json.load(open(K.OUT + "entity_sim.json")); FK = ["direct", "direct_rank", "n_direct", "n_shared", "wj", "pw_cos", "ph_shared", "link"]; fams = sorted(K.DOMAIN); TR = K.train_set()
def br(pid, fam, t): p = K.PAIRS.get(f"{pid}|{fam}|{t}"); return [p["f"][k] for k in FK] if p else [0.0] * len(FK)
def sides(q): return ((q["pid"], q["a"]), (q["pid"], q["b"])) if q["form"] == "within" else ((q["pid"], q["target"]), (q["pid_b"], q["target"]))
# verified effects of the training entities, by (family, target)
EFF = collections.defaultdict(dict)
for q in TR:
    for (p, t), e in zip(sides(q), q["eff"]): EFF[(q["fam"], t)][p] = abs(e)
TYP = {k: float(np.median(list(v.values()))) for k, v in EFF.items()}; FM = {f: float(np.median([v for (ff, _), v in TYP.items() if ff == f]) or 0.1) for f in fams}
def kern(pid, fam, t, tau):
    d = EFF.get((fam, t), {}); js = [j for j in d if j != pid and j in SIM.get(pid, {})]
    if not js: return TYP.get((fam, t), FM[fam])
    w = np.exp(np.array([SIM[pid][j] for j in js]) / tau); return float(np.sum(w * np.array([d[j] for j in js])) / w.sum())
NONE = collections.defaultdict(lambda: [0, 0])
for q in TR:
    if q["form"] == "cross": NONE[(q["fam"], q["target"])][0] += q["gold"] == 2; NONE[(q["fam"], q["target"])][1] += 1; NONE[q["fam"]][0] += q["gold"] == 2; NONE[q["fam"]][1] += 1
def feats(q, kind, tau=0.1):
    f = q["fam"]; s = FM[f] + 1e-6; (pa, ta), (pb, tb) = sides(q); oh = [1.0 if f == g else 0.0 for g in fams]
    if q["form"] == "within": a, b = TYP.get((f, ta), FM[f]), TYP.get((f, tb), FM[f]); blind = [a / s, b / s, (a - b) / s, abs(a - b) / s] + oh
    else: c = NONE.get((f, ta)) or NONE[f]; blind = [c[0] / max(1, c[1]), TYP.get((f, ta), FM[f]) / s] + oh
    x = list(blind)
    if kind in ("kgfeat", "kgall"): A, B = br(pa, f, ta), br(pb, f, tb); x += A + B + [u - v for u, v in zip(A, B)]
    if kind in ("kgkernel", "kgall"): a, b = kern(pa, f, ta, tau), kern(pb, f, tb, tau); x += [a / s, b / s, (a - b) / s, abs(a - b) / s]
    return x
def groups(qs): return np.array([q["pid"] for q in qs])
class ByDomain:
    """one classifier per domain (disease / genetics / drug): the graph features mean different things in each, and the domains differ a lot in size. Model type and temperature are chosen per domain on the validation entities."""
    def __init__(self, kind, tr, va):
        self.kind = kind; self.m = {}; self.note = []
        for d in ("disease", "genetics", "drug"):
            t = [q for q in tr if K.DOMAIN[q["fam"]] == d]; v = [q for q in va if K.DOMAIN[q["fam"]] == d]; yt = np.array([q["gold"] for q in t]); yv = np.array([q["gold"] for q in v]); cands = []
            for tau in ((0.1,) if kind in ("blind", "kgfeat") else (0.03, 0.1, 0.3)):
                Xt = np.array([feats(q, kind, tau) for q in t]); Xv = np.array([feats(q, kind, tau) for q in v])
                for nm, mk in (("logit", lambda: LogisticRegression(max_iter=4000, C=0.3)), ("gbm", lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, l2_regularization=2.0, min_samples_leaf=15, random_state=0))):
                    m = mk().fit(Xt, yt); cands.append(((m.predict(Xv) == yv).mean(), nm, tau, m))
            acc, nm, tau, m = max(cands, key=lambda c: c[0]); self.m[d] = (m, tau); self.note.append(f"{d}: {nm} tau {tau} val {100 * acc:.1f}")
    def predict(self, qs):
        out = np.zeros(len(qs), int)
        for d, (m, tau) in self.m.items():
            ix = [i for i, q in enumerate(qs) if K.DOMAIN[q["fam"]] == d]
            if ix: out[ix] = m.predict(np.array([feats(qs[i], self.kind, tau) for i in ix]))
        return out
for form in ("within", "cross"):
    tr = [q for q in TR if q["form"] == form]; ytr = np.array([q["gold"] for q in tr]); va = K.questions(form, "val"); maj = int(collections.Counter(ytr).most_common(1)[0][0]); print(f"\n== {form}: train {len(tr)}, val {len(va)}, test {len(K.questions(form, 'test'))}")
    for kind in ("commonest", "blind", "kgfeat", "kgkernel", "kgall"):
        model = None if kind == "commonest" else ByDomain(kind, tr, va)
        for split in ("val", "test"):
            qs = K.questions(form, split); g = np.array([q["gold"] for q in qs]); p = np.full(len(qs), maj) if model is None else model.predict(qs)
            json.dump(dict(name="mf_" + kind, kg="mf", set=form, split=split, qids=[q["qid"] for q in qs], pred=[int(x) for x in p]), open(K.OUT + f"pred_mf_{kind}__mf__{form}__{split}.json", "w"))
            if split == "test": dom = np.array([K.DOMAIN[q["fam"]] for q in qs]); print(f"   {kind:10s} test {100 * (p == g).mean():5.1f} | " + " ".join(f"{d} {100 * (p[dom == d] == g[dom == d]).mean():.1f}" for d in ("disease", "genetics", "drug")) + " | " + " ".join(f"{f} {100 * (p[[q['fam'] == f for q in qs]] == g[[q['fam'] == f for q in qs]]).mean():.0f}" for f in fams), "(" + "; ".join(model.note) + ")" if model else "")
