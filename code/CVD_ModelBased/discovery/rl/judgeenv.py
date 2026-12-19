#!/usr/bin/env python3
"""Judgement task — shared pieces: the prompt, the model-free reference (what is typical for the two targets across training entities) and scoring. No data access."""
import os, json, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.dirname(HERE), "out", "rl") + "/"
SYS = "You are an expert in epidemiology, clinical pharmacology and human genetics. Answer from your own knowledge about what large population cohorts show; no data are available. Reply with ONLY the letter of the option you judge most likely."
def questions(split=None):
    # JUDGE_Q=judge_questions_x.json selects the entity-versus-entity questions
    Q = json.load(open(OUT + os.environ.get("JUDGE_Q", "judge_questions.json"))); return [q for q in Q if split is None or q["split"] == split]
def prompt(q): return [{"role": "system", "content": SYS}, {"role": "user", "content": q["question"] + "\n\nOptions:\n" + "\n".join(f"{'ABC'[i]}. {o}" for i, o in enumerate(q["options"])) + "\n\nAnswer (A, B or C):"}]
def typical_baseline():
    """a classifier that knows nothing about the entity: for every target, the typical absolute effect over the TRAINING entities; a 3-class logistic regression on (typical a, typical b, difference), fitted on the training questions."""
    from sklearn.linear_model import LogisticRegression
    tr = questions("train"); acc = collections.defaultdict(list)
    for q in tr: acc[(q["fam"], q["a"])].append(abs(q["eff"][0])); acc[(q["fam"], q["b"])].append(abs(q["eff"][1]))
    typ = {k: float(np.median(v)) for k, v in acc.items()}; fam_med = {f: float(np.median([v for (ff, _), v in typ.items() if ff == f])) for f in {k[0] for k in typ}}
    def feat(q):
        a = typ.get((q["fam"], q["a"]), fam_med.get(q["fam"], 0.1)); b = typ.get((q["fam"], q["b"]), fam_med.get(q["fam"], 0.1)); s = fam_med.get(q["fam"], 0.1) + 1e-6; return [a / s, b / s, (a - b) / s, abs(a - b) / s]
    fams = sorted(fam_med); onehot = lambda q: [1.0 if q["fam"] == f else 0.0 for f in fams]
    clf = LogisticRegression(max_iter=2000, C=1.0).fit([feat(q) + onehot(q) for q in tr], [q["gold"] for q in tr])
    return lambda qs: list(clf.predict([feat(q) + onehot(q) for q in qs]))
def report(name, qs, pred, ref=None, n_boot=2000):
    g = np.array([q["gold"] for q in qs]); p = np.array(pred); acc = (p == g).astype(float); cl = np.array([q["cluster"] for q in qs]); keys = list(dict.fromkeys(cl)); ix = {c: np.where(cl == c)[0] for c in keys}; rng = np.random.default_rng(0)
    def ci(v):
        bs = [v[np.concatenate([ix[keys[i]] for i in rng.integers(0, len(keys), len(keys))])].mean() for _ in range(n_boot)]; return 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
    lo, hi = ci(acc); fams = sorted({q["fam"] for q in qs}); s = f"{name:22s} {100 * acc.mean():5.1f}% [{lo:.1f}, {hi:.1f}] | " + " ".join(f"{f} {100 * acc[[q['fam'] == f for q in qs]].mean():.0f}" for f in fams)
    if ref is not None:
        d = acc - (np.array(ref) == g); lo, hi = ci(d); s += f" | minus reference {100 * d.mean():+.1f} [{lo:+.1f}, {hi:+.1f}]"
    return s

def masked(q):
    """the same question with the entity's name replaced by [hidden]."""
    T2 = json.load(open(OUT + "table2.json")) if not _C else _C["t2"]; G = json.load(open(OUT + "gene.json")) if not _C else _C["g"]; _C.setdefault("t2", T2); _C.setdefault("g", G)
    e = T2[q["pid"]]["entity"]; t = q["question"]
    for s in (f"genetic variant {e} (gene {G.get(e, '')})", f"genetic variant {e}", f"drug class {e}", f"condition {e}"): t = t.replace(s, s.split(" " + e)[0] + " [hidden]")
    return dict(q, question=t)
_C = {}
