#!/usr/bin/env python3
"""Is the severity of a disease already readable from the untrained model's representation of its NAME? (2026-12-14, development analysis)
g43_links.py found that one number per disease (its mean |effect| over the other targets, 'severity') decides about 90% of the two-disease questions,
and that the trained model ranks unseen diseases by it. Here: a ridge regression from the hidden state of the disease name (g44_embed.py, names only)
to the cohort severity, FITTED ON THE 60 TRAINING CONDITIONS ONLY (ridge penalty and layer chosen by leave-one-out inside them), then applied to
the conditions never trained on. Reported: Spearman of predicted and cohort severity on unseen conditions; the accuracy of the rule 'the entity
with the larger PREDICTED severity' on the two-disease questions (no answer about an unseen disease is used); agreement of the models with that rule;
the same probe on a trained model's representation; a control with the severities of the training conditions permuted.
Usage: python g45_probe.py -> out/g_probe.json"""
import json, os, collections, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; T2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json")); kind = {p: v["kind"] for p, v in T2.items()}; split = {p: v["split"] for p, v in T2.items()}
cell = {p: {(c["fam"], c["target"]): c["d"] for c in v["cands"]} for p, v in T2.items()}; FAM = {"C2D", "C2B", "B2C", "R2B", "G2B", "G2D", "G2C"}
def sev(e, f="C2D"):
    v = [abs(d) for (ff, t), d in cell[e].items() if ff == f]; return float(np.mean(v)) if v else np.nan
CO = [p for p in T2 if kind[p] == "cond" and not np.isnan(sev(p))]; TRN = [p for p in CO if split[p] == "train"]; UNS = {s: [p for p in CO if split[p] == s] for s in ("test", "val")}
def spear(u, v): return float(np.corrcoef(np.argsort(np.argsort(u)), np.argsort(np.argsort(v)))[0, 1])
def load(tag):
    z = np.load(H + f"out/g_embed_{tag}.npz"); ids = [str(i) for i in z["ids"]]; return {int(l): {p: z["emb"][i, j].astype(np.float64) for i, p in enumerate(ids)} for j, l in enumerate(z["layers"])}
def ridge_fit(X, y, lam):                                           # dual form: 60 samples, 3,584 dimensions
    mu = X.mean(0); Xc = X - mu; ym = y.mean(); al = np.linalg.solve(Xc @ Xc.T + lam * np.eye(len(y)), y - ym); return lambda Z: (Z - mu) @ (Xc.T @ al) + ym
def loo(X, y, lam): return spear(np.array([ridge_fit(np.delete(X, i, 0), np.delete(y, i), lam)(X[i:i + 1])[0] for i in range(len(y))]), y)
def probe(E, ytr, layer=None, lam=None):
    grid = [(L, lm) for L in E for lm in (1e2, 1e3, 1e4, 1e5, 1e6)] if layer is None else [(layer, lam)]
    sc = {(L, lm): loo(np.array([E[L][p] for p in TRN]), ytr, lm) for L, lm in grid}; L, lm = max(sc, key=sc.get)
    f = ridge_fit(np.array([E[L][p] for p in TRN]), ytr, lm); return L, lm, sc[(L, lm)], {p: float(f(E[L][p][None])[0]) for p in CO}
R = {}; ytr = np.log(np.array([sev(p) for p in TRN])); rng = np.random.default_rng(0)
for tag in ("base", "full_s2", "bal600_s5"):
    if not os.path.exists(H + f"out/g_embed_{tag}.npz"): continue
    E = load(tag); L, lm, cvr, pred = probe(E, ytr); o = dict(layer=L, penalty=lm, leave_one_out_spearman_training=round(cvr, 2))
    for s, P in UNS.items():
        u = np.array([pred[p] for p in P]); v = np.array([sev(p) for p in P]); bs = [spear(u[ix], v[ix]) for ix in (rng.integers(0, len(P), len(P)) for _ in range(2000)) if len(set(ix)) > 3]
        o[s] = dict(n=len(P), spearman=round(spear(u, v), 2), ci=[round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)])
    perm = [spear(np.array([probe(E, rng.permutation(ytr), L, lm)[3][p] for p in UNS["test"] + UNS["val"]]), np.array([sev(p) for p in UNS["test"] + UNS["val"]])) for _ in range(200)]
    u = np.array([pred[p] for p in UNS["test"] + UNS["val"]]); v = np.array([sev(p) for p in UNS["test"] + UNS["val"]]); o["unseen_pooled"] = round(spear(u, v), 2); o["permuted_training_severity"] = [round(float(np.mean(perm)), 2), round(float(np.percentile(perm, 97.5)), 2)]
    o["by_layer_unseen_pooled"] = {Lx: round(spear(np.array([probe(E, ytr, Lx, lm)[3][p] for p in UNS["test"] + UNS["val"]]), v), 2) for Lx in E}; R[tag] = o; R[tag]["_pred"] = pred
    print(f"probe on {tag}: layer {L}, penalty {lm:g}, leave-one-out inside training {cvr:.2f} | unseen test {o['test']} | unseen val {o['val']} | pooled {o['unseen_pooled']} | permuted control {o['permuted_training_severity']} | by layer {o['by_layer_unseen_pooled']}", flush=True)
# the probe as a rule on the two-disease questions
PRED = R["base"]["_pred"]
for suite, fn, MODELS in (("test", "suite_gtest.json", [("untrained", ["g_test_base"]), ("300 answers", [f"g_BAL_s{s}_r1_test" for s in (0, 1)]), ("1,200 answers", [f"g_BAL_s{s}_r4_test" for s in (0, 1)])]),
                          ("conf", "suite_gconf.json", [("untrained", ["gr_BASE_test"]), ("300 answers", [f"gc_BAL_s{s}_r1_test" for s in (2, 3, 4)]), ("1,200 answers", [f"gc_BAL_s{s}_r4_test" for s in (2, 3, 4)]), ("all 14,439 answers", [f"gr_FULL_s{s}_test" for s in (2, 3, 4)]),
                                                        ("control: answers permuted inside type", [f"gd_PERM1{h}_s{s}_test" for h in "AB" for s in (5, 6, 7)])])):
    T = json.load(open(H + fn)); ID = {x["id"]: i for i, x in enumerate(T)}
    def parse(x):
        tk = x["id"].split("|"); i = [j for j, t in enumerate(tk) if t in FAM][-1]; return tk[i], tk[i + 1], tk[i + 2:i + 4], x["meta"]["type"].split("|")[1]
    Q = [i for i, x in enumerate(T) if x["meta"]["type"].startswith("col|") and x["gold"] != 2 and all(e in PRED for e in parse(x)[2]) and all(kind.get(e) == "cond" for e in parse(x)[2])]
    gold = np.array([T[i]["gold"] for i in Q]); P = [parse(T[i]) for i in Q]
    def rule(score): return np.array([(lambda p: p if pol == "str" else 1 - p)(int(score(e[1], f, t) > score(e[0], f, t))) for f, t, e, pol in P])
    own = rule(lambda e, f, t: (lambda v: np.mean(v) if v else 0.0)([abs(d) for (ff, tt), d in cell[e].items() if ff == f and tt != t])); pr = rule(lambda e, f, t: PRED[e])
    cl = sorted({c for i in Q for c in (T[i]["meta"]["cluster"], T[i]["meta"].get("cluster_b") or T[i]["meta"]["cluster"])}); cx = {c: j for j, c in enumerate(cl)}
    c1 = np.array([cx[T[i]["meta"]["cluster"]] for i in Q]); c2 = np.array([cx[T[i]["meta"].get("cluster_b") or T[i]["meta"]["cluster"]] for i in Q])
    W = [(lambda b: b[c1] * np.where(c2 != c1, b[c2], 1.0))(np.bincount(rng.integers(0, len(cl), len(cl)), minlength=len(cl)).astype(float)) for _ in range(1000)]
    def est(v, m=None):
        m = np.ones(len(Q), bool) if m is None else m; f = lambda w: 100 * float((w[m] * v[m]).sum() / w[m].sum()) if w[m].sum() > 0 else np.nan; b = np.array([f(w) for w in W]); b = b[~np.isnan(b)]
        return [round(f(np.ones(len(Q))), 1), round(float(np.percentile(b, 2.5)), 1), round(float(np.percentile(b, 97.5)), 1)]
    o = dict(questions=len(Q), probe_rule=est((pr == gold).astype(float)), own_severity_rule=est((own == gold).astype(float)), probe_agrees_with_own_severity=est((pr == own).astype(float)), models={})
    for lab, files in MODELS:
        C = []
        for f_ in files:
            if not os.path.exists(H + f"out/{f_}.json"): continue
            d = json.load(open(H + f"out/{f_}.json")); ch = {}
            for id_, s0 in zip(d["ids"], d["s0"]): v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); ch[ID[id_]] = int(v[:2].argmax())
            C.append(np.array([ch[i] for i in Q]))
        if not C: continue
        right = pr == gold; o["models"][lab] = dict(accuracy=est(np.mean([(c == gold) for c in C], 0)), agrees_with_probe=est(np.mean([(c == pr) for c in C], 0)), probe_right=est(np.mean([(c == gold) for c in C], 0), right), probe_wrong=est(np.mean([(c == gold) for c in C], 0), ~right))
    R["rule_" + suite] = o; print(f"[{suite}] {len(Q)} two-disease questions | probe rule {o['probe_rule']} | own severity (oracle) {o['own_severity_rule']} | probe agrees with own severity {o['probe_agrees_with_own_severity']}")
    for lab, m in o["models"].items(): print(f"    {lab:40s} accuracy {m['accuracy']} | agrees with probe {m['agrees_with_probe']} | where probe right {m['probe_right']} | where probe wrong {m['probe_wrong']}")
for tag in ("base", "full_s2", "bal600_s5"):
    if tag in R: R[tag].pop("_pred")
json.dump(R, open(H + "out/g_probe.json", "w"), indent=1)
