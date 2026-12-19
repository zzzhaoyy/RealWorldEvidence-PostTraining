#!/usr/bin/env python3
"""Entity-versus-entity questions — report. CPU only; reads the saved predictions (out/rl/judgex_<name>_<split>.json).
References that use no language model:
  commonest answer            the most frequent answer in training
  target-only statistic       per (family, target): say "no clear difference" when that is the usual answer in training (both options share the target, so nothing else can be said without knowing the entities)
  name similarity (SapBERT)   each entity's effect on the target predicted as the name-similarity-weighted average over the TRAINING entities, then compared
  general strength (oracle)   uses the held-out data of the two entities on all OTHER targets: "which of the two is the stronger entity in general"; an upper reference for knowledge that is not specific to the target
Intervals: clusters of entities resampled; a question counts with the product of the multiplicities of its two clusters.
Usage: python rl/r62_cross_report.py [split=test]"""
import sys, os, json, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.environ["JUDGE_Q"] = "judge_questions_x.json"
import judgeenv as J
from sklearn.linear_model import LogisticRegression
split = sys.argv[1] if len(sys.argv) > 1 else "test"; T2 = json.load(open(J.OUT + "table2.json")); tr = J.questions("train"); qs = J.questions(split); g = np.array([q["gold"] for q in qs]); ytr = np.array([q["gold"] for q in tr]); fams = sorted({q["fam"] for q in tr})
oh = lambda q: [1.0 if q["fam"] == f else 0.0 for f in fams]
P = {}; maj = collections.Counter(ytr).most_common(1)[0][0]; P["commonest answer"] = np.full(len(qs), maj)
# target-only statistic
cnt = collections.defaultdict(collections.Counter)
for q in tr: cnt[(q["fam"], q["target"])][q["gold"]] += 1; cnt[q["fam"]][q["gold"]] += 1
def tgt_only(q):
    c = cnt.get((q["fam"], q["target"])) or cnt[q["fam"]]; n = sum(c.values()); return 2 if c[2] / n > 0.5 else maj if maj != 2 else 0
P["target-only statistic"] = np.array([tgt_only(q) for q in qs])
# effects by (family, target) and entity, per split (from the questions themselves)
def effects(Q):
    e = collections.defaultdict(dict)
    for q in Q: e[(q["fam"], q["target"])][q["pid"]] = abs(q["eff"][0]); e[(q["fam"], q["target"])][q["pid_b"]] = abs(q["eff"][1])
    return e
Etr, Ete = effects(tr), effects(qs); typ = {k: float(np.median(list(v.values()))) + 1e-6 for k, v in Etr.items()}; ftyp = {f: float(np.median([v for (ff, _), v in typ.items() if ff == f])) for f in fams}
# name similarity (SapBERT)
V = np.load(J.OUT + "judge_sapbert.npz")["V"]; allp = sorted({q["pid"] for q in J.questions(None)} | {q["pid_b"] for q in J.questions(None)}); old = sorted({q["pid"] for q in json.load(open(J.OUT + "judge_questions.json"))}); ixo = {p: i for i, p in enumerate(old)}
miss = [p for p in allp if p not in ixo]
if miss:
    import glob, torch
    from transformers import AutoTokenizer, AutoModel
    GENE = json.load(open(J.OUT + "gene.json")); d = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--cambridgeltl--SapBERT-from-PubMedBERT-fulltext/snapshots/*"))[0]; tok = AutoTokenizer.from_pretrained(d); m = AutoModel.from_pretrained(d).eval()
    def text(pid): x = T2[pid]; e = x["entity"]; return f"{GENE.get(e, e)} gene variant" if x["kind"] == "gene" else e.replace("_", " ")
    with torch.no_grad(): Vm = m(**tok([text(p) for p in miss], return_tensors="pt", padding=True)).last_hidden_state[:, 0].numpy()
    V = np.concatenate([V, Vm]); ixo.update({p: len(old) + i for i, p in enumerate(miss)})
V = V / np.linalg.norm(V, axis=1, keepdims=True); S = V @ V.T
def simpred(tau, e, key):
    d = Etr.get(key, {}); js = [j for j in d if j != e and T2[j]["kind"] == T2[e]["kind"]]
    if not js: return None
    w = np.exp(S[ixo[e], [ixo[j] for j in js]] / tau); return float(np.sum(w * np.array([d[j] for j in js])) / w.sum())
def sim_feats(tau, q):
    k = (q["fam"], q["target"]); a, b = simpred(tau, q["pid"], k), simpred(tau, q["pid_b"], k); s = typ.get(k, ftyp[q["fam"]])
    return None if a is None or b is None else [(a - b) / s, abs(a - b) / s, (a + b) / s] + oh(q)
ents = sorted({q["pid"] for q in tr} | {q["pid_b"] for q in tr}); rng = np.random.default_rng(0); fold = {e: i % 5 for i, e in enumerate(rng.permutation(ents))}; best = (-1, None)
for tau in (0.02, 0.05, 0.1, 0.2):
    F = np.array([sim_feats(tau, q) for q in tr]); fo = np.array([fold[q["pid"]] for q in tr]); a = np.mean([(LogisticRegression(max_iter=3000).fit(F[fo != k], ytr[fo != k]).predict(F[fo == k]) == ytr[fo == k]).mean() for k in range(5)]); best = max(best, (a, tau))
tau = best[1]; clf = LogisticRegression(max_iter=3000).fit([sim_feats(tau, q) for q in tr], ytr); F = [sim_feats(tau, q) for q in qs]; ok = np.array([f is not None for f in F]); sp = np.array(P["target-only statistic"]); sp[ok] = clf.predict([f for f in F if f is not None]); P["name similarity (SapBERT)"] = sp
# general strength oracle: the entity's mean relative effect over the OTHER targets of the family, from its own held-out data
def strength(E, tp):
    by = collections.defaultdict(dict)
    for (f, t), d in E.items():
        m = tp.get((f, t)) or (float(np.median(list(d.values()))) + 1e-6)
        for e, v in d.items(): by[(e, f)][t] = v / m
    return by
def st_feats(by, q):
    a = [v for t, v in by[(q["pid"], q["fam"])].items() if t != q["target"]]; b = [v for t, v in by[(q["pid_b"], q["fam"])].items() if t != q["target"]]
    if not a or not b: return None
    a, b = np.log(np.mean(a) + 0.05), np.log(np.mean(b) + 0.05); return [a - b, abs(a - b), a + b] + oh(q)
Btr = strength(Etr, typ); Bte = strength(Ete, {}); Ft = [st_feats(Btr, q) for q in tr]; kt = np.array([f is not None for f in Ft]); clf2 = LogisticRegression(max_iter=3000).fit([f for f in Ft if f is not None], ytr[kt]); F2 = [st_feats(Bte, q) for q in qs]; ok2 = np.array([f is not None for f in F2])
so = np.array(P["target-only statistic"]); so[ok2] = clf2.predict([f for f in F2 if f is not None]); P["general strength (oracle)"] = so
for nm, f in (("untrained Qwen-7B", "base"), ("trained on within-entity questions", "within_sft"), ("trained on entity-vs-entity", "sft")):
    p = J.OUT + f"judgex_{f}_{split}.json"
    if os.path.exists(p): d = json.load(open(p)); assert d["qids"] == [q["qid"] for q in qs]; P[nm] = np.array(d["pred"])
ca = np.array([q["cluster"] for q in qs]); cb = np.array([q["cluster_b"] for q in qs]); keys = sorted(set(ca) | set(cb)); ki = {c: i for i, c in enumerate(keys)}; ia = np.array([ki[c] for c in ca]); ib = np.array([ki[c] for c in cb]); rng = np.random.default_rng(0); W = []
for _ in range(2000): m = np.bincount(rng.integers(0, len(keys), len(keys)), minlength=len(keys)); W.append(np.where(ia == ib, m[ia], m[ia] * m[ib]).astype(float))
def ci(v, mask=None):
    v = v if mask is None else v[mask]; bs = [np.sum(w[mask] * v) / max(1e-9, w[mask].sum()) if mask is not None else np.sum(w * v) / max(1e-9, w.sum()) for w in W]; return 100 * v.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
ents_te = {q["pid"] for q in qs} | {q["pid_b"] for q in qs}; print(f"== {split}: {len(qs)} questions, {len(ents_te)} unseen entities, {len({(q['fam'], q['target']) for q in qs})} (family, target) | gold a/b/none {dict(collections.Counter(int(x) for x in g))}")
ref = "trained on entity-vs-entity" if "trained on entity-vs-entity" in P else None
for nm, p in P.items():
    a = (p == g).astype(float); s = f"  {nm:36s} %5.1f [%.1f, %.1f]" % ci(a) + " | " + " ".join(f"{f} {100 * a[[q['fam'] == f for q in qs]].mean():.0f}" for f in fams)
    if ref and nm != ref: s += " | trained minus this %+.1f [%+.1f, %+.1f]" % ci((P[ref] == g).astype(float) - a)
    print(s)
if ref:
    t = P[ref]; b = P["untrained Qwen-7B"]; so = P["general strength (oracle)"]; twin = ca == cb; seen = np.array([(q["fam"], q["target"]) in Etr for q in qs]); print("\nsubsets (n | commonest, target-only, name similarity, general strength oracle, untrained, trained):")
    for nm, m in (("two entities of the same cluster (near twins)", twin), ("different clusters", ~twin), ("target was a target in training", seen), ("target never used in training", ~seen), ("truth is a named entity", g != 2), ("truth is 'no clear difference'", g == 2), ("general-strength oracle is wrong", so != g), ("general-strength oracle is right", so == g)):
        if m.sum(): print(f"   {nm:46s} {m.sum():5d} | " + "  ".join(f"{100 * (P[k][m] == g[m]).mean():5.1f}" for k in ("commonest answer", "target-only statistic", "name similarity (SapBERT)", "general strength (oracle)", "untrained Qwen-7B", ref)))
    d = g != 2; print(f"\n   directional questions (n={d.sum()}): trained picks the right entity {100 * (t[d] == g[d]).mean():.1f}%, the wrong entity {100 * ((t[d] != g[d]) & (t[d] != 2)).mean():.1f}%, 'no clear difference' {100 * (t[d] == 2).mean():.1f}% | untrained: {100 * (b[d] == g[d]).mean():.1f} / {100 * ((b[d] != g[d]) & (b[d] != 2)).mean():.1f} / {100 * (b[d] == 2).mean():.1f}")
    nn = d & (t != 2); print(f"   when the trained model names an entity on a directional question (n={nn.sum()}): right entity {100 * (t[nn] == g[nn]).mean():.1f}% (coin = 50) | untrained {100 * (b[d & (b != 2) & (b >= 0)] == g[d & (b != 2) & (b >= 0)]).mean():.1f}% | general-strength oracle {100 * (so[d & (so != 2)] == g[d & (so != 2)]).mean():.1f}%")
    print(f"   answers given: trained {dict(collections.Counter(int(x) for x in t))}, untrained {dict(collections.Counter(int(x) for x in b))}")
json.dump({k: [int(x) for x in v] for k, v in P.items()}, open(J.OUT + f"judgex_report_{split}.json", "w"))
