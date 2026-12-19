#!/usr/bin/env python3
"""Judgement task — is the gain from the entity's name explained by similarity that the UNTRAINED model already encodes?
No fine-tuning here. The untrained model only supplies a vector for each entity name. For a test entity, the effect on a target is predicted as the similarity-weighted average of the verified effects of the TRAINING entities
(weights from the cosine of the name vectors), and the answer is derived from the two predicted effects by the same small logistic model as the entity-blind statistic.
Layer and temperature are chosen by leaving one training entity out; the test split is used once.
Usage: CUDA_VISIBLE_DEVICES=0 python rl/r57_judge_embed.py   ->  out/rl/judge_embed.json"""
import sys, os, json, collections
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import judgeenv as J
from sklearn.linear_model import LogisticRegression
MODEL = "/path/to/scratch/models/Qwen2.5-7B-Instruct"; T2 = json.load(open(J.OUT + "table2.json")); GENE = json.load(open(J.OUT + "gene.json")); Q = J.questions(); tr = [q for q in Q if q["split"] == "train"]
def text(pid):
    x = T2[pid]; e = x["entity"]
    return {"gene": f"genetic variant {e} (gene {GENE.get(e, '')})", "drug": f"drug class {e.replace('_', ' ')}", "cond": f"condition {e.replace('_', ' ')}"}[x["kind"]]
pids = sorted({q["pid"] for q in Q}); cache = J.OUT + "judge_embed_vectors.npz"
if not os.path.exists(cache):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL); m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0}).eval(); V = collections.defaultdict(list)
    for p in pids:
        enc = tok(text(p), return_tensors="pt").to(0)
        with torch.no_grad(): hs = m(**enc, output_hidden_states=True).hidden_states
        for L in (8, 14, 20, 24, 28): V[L].append(hs[L][0].float().mean(0).cpu().numpy())
    np.savez(cache, **{f"L{L}": np.array(v) for L, v in V.items()}); del m; torch.cuda.empty_cache()
Z = np.load(cache); ix = {p: i for i, p in enumerate(pids)}
eff = collections.defaultdict(dict)                                  # (fam, target) -> {training entity: |effect|}
for q in tr: eff[(q["fam"], q["a"])][q["pid"]] = abs(q["eff"][0]); eff[(q["fam"], q["b"])][q["pid"]] = abs(q["eff"][1])
typ = {k: float(np.median(list(v.values()))) for k, v in eff.items()}; fam_med = {f: float(np.median([v for (ff, _), v in typ.items() if ff == f])) for f in {k[0] for k in typ}}; fams = sorted(fam_med)
def sims(L):
    X = Z[f"L{L}"]; X = X - X[[ix[p] for p in {q["pid"] for q in tr}]].mean(0); X = X / np.linalg.norm(X, axis=1, keepdims=True); return X @ X.T
def pred(S, tau, e, f, t):
    d = eff.get((f, t), {}); js = [j for j in d if j != e and T2[j]["kind"] == T2[e]["kind"]]
    if not js: return typ.get((f, t), fam_med.get(f, 0.1))
    w = np.exp(S[ix[e], [ix[j] for j in js]] / tau); return float(np.sum(w * np.array([d[j] for j in js])) / w.sum())
def feats(S, tau, q, blind=False):
    f = q["fam"]; s = fam_med.get(f, 0.1) + 1e-6; ta, tb = typ.get((f, q["a"]), fam_med.get(f, 0.1)), typ.get((f, q["b"]), fam_med.get(f, 0.1)); base = [ta / s, tb / s, (ta - tb) / s, abs(ta - tb) / s] + [1.0 if f == g else 0.0 for g in fams]
    if blind: return base
    a, b = pred(S, tau, q["pid"], f, q["a"]), pred(S, tau, q["pid"], f, q["b"]); return base + [a / s, b / s, (a - b) / s, abs(a - b) / s]
def fit_eval(S, tau, test, blind=False):
    clf = LogisticRegression(max_iter=3000, C=1.0).fit([feats(S, tau, q, blind) for q in tr], [q["gold"] for q in tr]); return np.array(clf.predict([feats(S, tau, q, blind) for q in test]))
# choose layer and temperature inside the training entities (5 folds of entities; the features of a training entity never use its own effects)
ents = sorted({q["pid"] for q in tr}); rng = np.random.default_rng(0); fold = {e: i % 5 for i, e in enumerate(rng.permutation(ents))}; best = (-1, None, None)
for L in (8, 14, 20, 24, 28):
    S = sims(L)
    for tau in (0.03, 0.06, 0.12, 0.25):
        F = np.array([feats(S, tau, q) for q in tr]); y = np.array([q["gold"] for q in tr]); fo = np.array([fold[q["pid"]] for q in tr]); a = np.mean([(LogisticRegression(max_iter=3000).fit(F[fo != k], y[fo != k]).predict(F[fo == k]) == y[fo == k]).mean() for k in range(5)])
        if a > best[0]: best = (a, L, tau)
        print(f"   layer {L:2d} tau {tau:.2f}: accuracy inside training entities {100 * a:.1f}", flush=True)
_, L, tau = best; S = sims(L); print(f"chosen: layer {L}, tau {tau}")
out = {}
for split in ("val", "test"):
    qs = J.questions(split); g = np.array([q["gold"] for q in qs]); pb = fit_eval(S, tau, qs, blind=True); pe = fit_eval(S, tau, qs); out[split] = dict(qids=[q["qid"] for q in qs], blind=[int(x) for x in pb], embed=[int(x) for x in pe])
    print(f"\n== {split}: {len(qs)} questions, {len({q['pid'] for q in qs})} entities"); print("  " + J.report("entity-blind statistic", qs, pb)); print("  " + J.report("+ name similarity (untrained)", qs, pe, ref=pb))
    for nm, f in (("fine-tuned, name shown", f"judge_sft_{split}.json"), ("untrained model, name shown", f"judge_base_{split}.json")):
        if os.path.exists(J.OUT + f): print("  " + J.report(nm, qs, json.load(open(J.OUT + f))["pred"], ref=pe))
    # nearest training entities by name vector, for the record
    if split == "test":
        trs = [e for e in ents]; near = {}
        for e in sorted({q["pid"] for q in qs}):
            c = [j for j in trs if T2[j]["kind"] == T2[e]["kind"]]; o = np.argsort(-S[ix[e], [ix[j] for j in c]])[:3]; near[T2[e]["entity"]] = [T2[c[i]]["entity"] for i in o]
        out["nearest_training_entities"] = near; print("\nnearest training entities by name vector:"); [print(f"   {k:26s} {v}") for k, v in near.items()]
json.dump(dict(layer=L, tau=tau, **out), open(J.OUT + "judge_embed.json", "w"))
