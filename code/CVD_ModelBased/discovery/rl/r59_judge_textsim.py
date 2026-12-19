#!/usr/bin/env python3
"""Judgement task — is the gain on unseen entities just "this name looks like a training entity, copy its answers"?
Name similarity comes from SapBERT (a biomedical entity-name model, local copy), never from the data.
 (1) TEXT-SIMILARITY TRANSFER: copy the verified answers of the k training entities with the most similar names (same kind); and a kernel version (similarity-weighted effects + the small logistic model).
 (2) FOLLOW TEST: questions where the most similar training entity has a DIFFERENT verified answer than the test entity — does the fine-tuned model give the truth or the neighbour's answer?
 (3) TWIN TEST: pairs of TEST entities with similar names; the same question asked of both, with different true answers — does the model give two different, correct answers?
Usage: python rl/r59_judge_textsim.py   (CPU is enough)  ->  out/rl/judge_textsim.json"""
import sys, os, json, glob, collections, itertools
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import judgeenv as J
from sklearn.linear_model import LogisticRegression
T2 = json.load(open(J.OUT + "table2.json")); GENE = json.load(open(J.OUT + "gene.json")); Q = J.questions(); tr = [q for q in Q if q["split"] == "train"]; te = [q for q in Q if q["split"] == "test"]; M = json.load(open(J.OUT + "judge_mask_test.json"))
g = np.array([q["gold"] for q in te]); named = np.array(M["trained_named"]); hid = np.array(M["trained_hidden"]); base = np.array(M["base_named"]); typ = np.array(J.typical_baseline()(te)); ent = np.array([q["pid"] for q in te])
def text(pid):
    x = T2[pid]; e = x["entity"]; return f"{GENE.get(e, e)} gene variant" if x["kind"] == "gene" else e.replace("_", " ").replace(" z", " and z-drugs") if x["kind"] == "drug" else e.replace("_", " ")
pids = sorted({q["pid"] for q in Q}); cache = J.OUT + "judge_sapbert.npz"
if not os.path.exists(cache):
    from transformers import AutoTokenizer, AutoModel
    d = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--cambridgeltl--SapBERT-from-PubMedBERT-fulltext/snapshots/*"))[0]; tok = AutoTokenizer.from_pretrained(d); m = AutoModel.from_pretrained(d).eval()
    with torch.no_grad(): V = m(**tok([text(p) for p in pids], return_tensors="pt", padding=True)).last_hidden_state[:, 0].numpy()
    np.savez(cache, V=V)
V = np.load(cache)["V"]; V = V / np.linalg.norm(V, axis=1, keepdims=True); ix = {p: i for i, p in enumerate(pids)}; S = V @ V.T; trents = sorted({q["pid"] for q in tr})
ans = collections.defaultdict(dict)
for q in tr:
    ans[q["pid"]][(q["fam"], q["a"], q["b"])] = q["gold"]; ans[q["pid"]][(q["fam"], q["b"], q["a"])] = {0: 1, 1: 0, 2: 2}[q["gold"]]
def neighbours(e): c = [j for j in trents if T2[j]["kind"] == T2[e]["kind"]]; return [c[i] for i in np.argsort(-S[ix[e], [ix[j] for j in c]])]
NB = {e: neighbours(e) for e in sorted(set(ent))}
print("most similar training entities by name (SapBERT cosine):")
for e in sorted(NB, key=lambda e: T2[e]["kind"]): print(f"   {T2[e]['entity']:26s} " + ", ".join(f"{T2[j]['entity']} {S[ix[e], ix[j]]:.2f}" for j in NB[e][:3]))
cl = np.array([q["cluster"] for q in te]); keys = list(dict.fromkeys(cl)); ixc = {c: np.where(cl == c)[0] for c in keys}
def ci(v):
    rng = np.random.default_rng(0); bs = [v[np.concatenate([ixc[keys[i]] for i in rng.integers(0, len(keys), len(keys))])].mean() for _ in range(2000)]; return 100 * v.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
# (1) copy by name similarity
print(f"\n(1) TEXT-SIMILARITY TRANSFER   test: {len(te)} questions, {len(NB)} unseen entities | commonest answer {100 * (g == 2).mean():.1f}, entity-blind statistic {100 * (typ == g).mean():.1f}, fine-tuned hidden {100 * (hid == g).mean():.1f}, fine-tuned named {100 * (named == g).mean():.1f}")
res = {}
for k in (1, 3, 5):
    out = np.array(typ); cov = np.zeros(len(te), bool)
    for i, q in enumerate(te):
        votes = [ans[j].get((q["fam"], q["a"], q["b"])) for j in NB[q["pid"]]]; votes = [v for v in votes[:max(k * 4, 8)] if v is not None][:k]
        if votes: out[i] = collections.Counter(votes).most_common(1)[0][0]; cov[i] = True
    res[f"copy{k}"] = out; print(f"   copy the answers of the {k} most name-similar training entit{'y' if k == 1 else 'ies'} (else the blind statistic): %.1f [%.1f, %.1f]" % ci((out == g).astype(float)), f"| pairs found {100 * cov.mean():.0f}%; on those: copy {100 * (out[cov] == g[cov]).mean():.1f}, fine-tuned {100 * (named[cov] == g[cov]).mean():.1f}, blind {100 * (typ[cov] == g[cov]).mean():.1f}")
    print("        fine-tuned minus this: %+.1f [%+.1f, %+.1f]" % ci((named == g).astype(float) - (out == g)))
# kernel version: similarity-weighted |effect| over training entities + logistic model fitted inside the training entities
eff = collections.defaultdict(dict)
for q in tr: eff[(q["fam"], q["a"])][q["pid"]] = abs(q["eff"][0]); eff[(q["fam"], q["b"])][q["pid"]] = abs(q["eff"][1])
tmed = {k: float(np.median(list(v.values()))) for k, v in eff.items()}; fam_med = {f: float(np.median([v for (ff, _), v in tmed.items() if ff == f])) for f in {k[0] for k in tmed}}; fams = sorted(fam_med)
def pred(tau, e, f, t):
    d = eff.get((f, t), {}); js = [j for j in d if j != e and T2[j]["kind"] == T2[e]["kind"]]
    if not js: return tmed.get((f, t), fam_med.get(f, 0.1))
    w = np.exp(S[ix[e], [ix[j] for j in js]] / tau); return float(np.sum(w * np.array([d[j] for j in js])) / w.sum())
def feats(tau, q):
    f = q["fam"]; s = fam_med.get(f, 0.1) + 1e-6; ta, tb = tmed.get((f, q["a"]), fam_med.get(f, 0.1)), tmed.get((f, q["b"]), fam_med.get(f, 0.1)); a, b = pred(tau, q["pid"], f, q["a"]), pred(tau, q["pid"], f, q["b"])
    return [ta / s, tb / s, (ta - tb) / s, abs(ta - tb) / s] + [1.0 if f == h else 0.0 for h in fams] + [a / s, b / s, (a - b) / s, abs(a - b) / s]
rng = np.random.default_rng(0); fold = {e: i % 5 for i, e in enumerate(rng.permutation(trents))}; y = np.array([q["gold"] for q in tr]); fo = np.array([fold[q["pid"]] for q in tr]); best = (-1, None)
for tau in (0.02, 0.05, 0.1, 0.2, 0.5):
    F = np.array([feats(tau, q) for q in tr]); a = np.mean([(LogisticRegression(max_iter=3000).fit(F[fo != k], y[fo != k]).predict(F[fo == k]) == y[fo == k]).mean() for k in range(5)]); best = max(best, (a, tau))
tau = best[1]; clf = LogisticRegression(max_iter=3000).fit([feats(tau, q) for q in tr], y); kern = np.array(clf.predict([feats(tau, q) for q in te])); res["kernel"] = kern
print(f"   similarity-weighted effects (temperature {tau} chosen inside training entities, {100 * best[0]:.1f} there): %.1f [%.1f, %.1f]" % ci((kern == g).astype(float)), "| fine-tuned minus this: %+.1f [%+.1f, %+.1f]" % ci((named == g).astype(float) - (kern == g)))
# (2) follow test
print("\n(2) FOLLOW TEST   the most name-similar training entity that has the same question; cases where its verified answer differs from the truth for the test entity")
nb = np.full(len(te), -1)
for i, q in enumerate(te):
    for j in NB[q["pid"]][:8]:
        v = ans[j].get((q["fam"], q["a"], q["b"]))
        if v is not None: nb[i] = v; break
has = nb >= 0; same = has & (nb == g); diff = has & (nb != g)
print(f"   questions with such a neighbour: {has.sum()} | neighbour's answer equals the truth: {same.sum()} ({100 * same.sum() / has.sum():.0f}%), differs: {diff.sum()}")
for nm, p in (("fine-tuned, name shown", named), ("fine-tuned, name hidden", hid), ("untrained", base), ("entity-blind statistic", typ)):
    print(f"   {nm:24s} neighbour right -> correct {100 * (p[same] == g[same]).mean():5.1f} | neighbour wrong (n={diff.sum()}) -> gives the truth {100 * (p[diff] == g[diff]).mean():5.1f}, gives the neighbour's answer {100 * (p[diff] == nb[diff]).mean():5.1f}, gives the third answer {100 * ((p[diff] != g[diff]) & (p[diff] != nb[diff])).mean():5.1f}")
ents_d = collections.Counter(ent[diff]); print("   'neighbour wrong' questions come from", len(ents_d), "entities; per entity (n, fine-tuned gives truth %):", ", ".join(f"{T2[e]['entity']} {n}/{100 * (named[(ent == e) & diff] == g[(ent == e) & diff]).mean():.0f}" for e, n in ents_d.most_common(12)))
# (3) twin test
TW = [("type1_diabetes", "type2_diabetes"), ("type2_diabetes", "diabetic_eye_disease"), ("type1_diabetes", "diabetic_eye_disease"), ("angina", "ischaemic_heart_disease"), ("angina", "myocardial_infarction"), ("ischaemic_heart_disease", "myocardial_infarction"),
      ("pulmonary_embolism", "venous_thromboembolism"), ("peptic_ulcer", "reflux_disease"), ("asthma", "copd"), ("rs10455872", "rs3798220"), ("statin", "ezetimibe"), ("statin", "fibrate"), ("ezetimibe", "fibrate"), ("varicose_veins", "venous_thromboembolism")]
name2pid = {T2[e]["entity"]: e for e in NB}; qi = {(q["pid"], q["fam"], q["a"], q["b"]): i for i, q in enumerate(te)}
print("\n(3) TWIN TEST   two TEST entities with similar names (list fixed before looking), the same question asked of both")
print(f"   {'pair':46s} {'name sim':>8s} {'shared':>6s} {'truth differs':>13s} | on those: fine-tuned both right, same answer to both | untrained both right | blind both right")
tot = collections.Counter(); rows = []
for a, b in TW:
    pa, pb = name2pid[a], name2pid[b]; sh = [(qi[k], qi[(pb,) + k[1:]]) for k in qi if k[0] == pa and (pb,) + k[1:] in qi]; df = [(i, j) for i, j in sh if g[i] != g[j]]
    if not df: print(f"   {a + ' / ' + b:46s} {S[ix[pa], ix[pb]]:8.2f} {len(sh):6d} {0:13d}"); continue
    I, Jx = np.array([i for i, _ in df]), np.array([j for _, j in df]); r = {nm: int(((p[I] == g[I]) & (p[Jx] == g[Jx])).sum()) for nm, p in (("ft", named), ("base", base), ("blind", typ), ("hid", hid))}; sm = int((named[I] == named[Jx]).sum()); one = int(((named[I] == g[I]) ^ (named[Jx] == g[Jx])).sum())
    print(f"   {a + ' / ' + b:46s} {S[ix[pa], ix[pb]]:8.2f} {len(sh):6d} {len(df):13d} | {r['ft']:3d} ({100 * r['ft'] / len(df):3.0f}%), {sm:3d} ({100 * sm / len(df):3.0f}%) | {r['base']:3d} ({100 * r['base'] / len(df):3.0f}%) | {r['blind']:3d} ({100 * r['blind'] / len(df):3.0f}%)")
    tot.update(dict(n=len(df), ft=r["ft"], base=r["base"], blind=r["blind"], hid=r["hid"], same=sm, one=one, shared=len(sh))); rows.append(dict(pair=[a, b], shared=len(sh), differs=len(df), **r, same=sm))
n = tot["n"]; print(f"   ALL: shared {tot['shared']}, truth differs {n} | fine-tuned both right {tot['ft']} ({100 * tot['ft'] / n:.1f}%), exactly one right {tot['one']} ({100 * tot['one'] / n:.1f}%), same answer to both {tot['same']} ({100 * tot['same'] / n:.1f}%) | name hidden both right {tot['hid']} ({100 * tot['hid'] / n:.1f}%) | untrained both right {tot['base']} ({100 * tot['base'] / n:.1f}%) | entity-blind both right {tot['blind']} (it gives one answer to both by construction)")
json.dump(dict(neighbours={T2[e]["entity"]: [T2[j]["entity"] for j in NB[e][:5]] for e in NB}, twins=rows, total=dict(tot), follow=dict(has=int(has.sum()), same=int(same.sum()), diff=int(diff.sum()))), open(J.OUT + "judge_textsim.json", "w"))
