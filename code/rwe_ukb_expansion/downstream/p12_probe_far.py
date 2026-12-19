#!/usr/bin/env python3
"""Hidden-state probe, step 3 (2026-12-03): does the 'which option is stronger' read-out learned on the MAIN training questions also read questions of another
operator and another population?
  sub_test   effect modification ('in which of two groups of people is this effect stronger?'); directional gold only. Also reported: share of picks of the
             higher-risk group (60+, diabetes, obesity, men, current smokers); gold is in that group in 11.6% (d34_contrast_risk.py).
  FinnGen    fin_within / fin_cross (e31_finngen_bank.py), all directional (|z| >= 3).
Probe: fitted exactly as in p11 (training rows of <name>.npz, both cohorts, standardised, logistic without intercept, C by grouped 3-fold CV over training
entities), applied to far_<name>.npz (p10 --no-train). Every layer is shown; the layer chosen in p11 (out/probe_<name>.json best_layer) is marked.
Compared with the model's own letters (position-free margin when both orders were scored).
Usage: python p12_probe_far.py base [sft_s0]  ->  out/probe_far_<names>.txt / .json"""
import json, sys, os, ast, re, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
H = os.path.dirname(os.path.abspath(__file__)) + "/"; B = os.path.dirname(os.path.dirname(H)) + "/"; CACHE = "/path/to/scratch/probe_cache/"
def msgs(m): return ast.literal_eval(m) if isinstance(m, str) else m
TR = {r["id"]: r for r in json.load(open(B + "data/sft_joint.json"))}
def ent(r):
    e = ast.literal_eval(r["condition_entities"]) if isinstance(r.get("condition_entities"), str) else r.get("condition_entities")
    return r["cohort"] + ":" + (str(sorted(e)) if e else r["qid"].split("|")[0])
Q = {x["id"]: x for f in ("suite.json", "suite_fin.json") for x in json.load(open(H + f)) if x["set"] in ("sub_test", "fin_within", "fin_cross") and x["gold"] != 2}
RISK = ("people aged 60 or older at baseline", "people with diabetes at baseline", "people with obesity (BMI of 30 or more)", "men", "current smokers")
def riskpos(x): o = re.findall(r"\n([AB])\. (.*)", x["messages"][1]["content"]); return 0 if o[0][1] in RISK else 1
SETS = ["sub_test", "fin_within", "fin_cross"]
def model_pick(run):
    out = {}
    for f in (f"out/{run}.json", f"out/fin_{run}.json"):
        if not os.path.exists(H + f): continue
        d = json.load(open(H + f)); s1 = d.get("s1", {})
        out.update({i: 0 if (s[0] - s[1]) + ((s1[i][0] - s1[i][1]) if i in s1 else 0.0) > 0 else 1 for i, s in zip(d["ids"], d["s0"])})
    return out
def summary(pick, st):
    xs = [x for x in Q.values() if x["set"] == st and x["id"] in pick]
    if not xs: return None
    r = dict(n=len(xs), acc=100 * np.mean([pick[x["id"]] == x["gold"] for x in xs]))
    if st == "sub_test": r["risk"] = 100 * np.mean([pick[x["id"]] == riskpos(x) for x in xs])
    return r
names = sys.argv[1:] or ["base"]; J = {}; lines = []
def L(s=""): print(s, flush=True); lines.append(s)
for name in names:
    z = np.load(CACHE + name + ".npz"); zf = np.load(CACHE + f"far_{name}.npz"); ids = list(z["ids"]); part = z["part"]; LAY = [int(l) for l in z["layers"]]
    X = z["h_orig"].astype(np.float32) - z["h_swap"].astype(np.float32); fid = list(zf["ids"]); XF = zf["h_orig"].astype(np.float32) - zf["h_swap"].astype(np.float32)
    tr = [k for k, (i, p) in enumerate(zip(ids, part)) if p == "train" and msgs(TR[i]["messages"])[-1]["content"] in "AB"]
    y = np.array([msgs(TR[ids[k]]["messages"])[-1]["content"] == "A" for k in tr], int); grp = np.array([ent(TR[ids[k]]) for k in tr])
    bl = json.load(open(H + f"out/probe_{name}.json"))[name]["best_layer"] if os.path.exists(H + f"out/probe_{name}.json") else 24
    J[name] = dict(model={}, probe={}, best_layer=bl); mp = model_pick(name)
    L(f"\n=== {name}: probe fitted on {len(tr)} directional training questions (both cohorts); far questions {sum(1 for i in fid if i in Q)}")
    for st in SETS:
        s = summary(mp, st)
        if s: J[name]["model"][st] = s; L(f"  model's own letters  {st:10s} n {s['n']:5d}  accuracy {s['acc']:5.1f}" + (f"  picks higher-risk group {s['risk']:5.1f}%" if "risk" in s else ""))
    for li, lay in enumerate(LAY):
        Xt = X[tr][:, li]; mu, sd = Xt.mean(0), Xt.std(0) + 1e-3; Xs = (Xt - mu) / sd; best = None
        for C in (1e-3, 1e-2, 1e-1):
            acc = []
            for a, b in GroupKFold(3).split(Xs, y, grp):
                clf = LogisticRegression(C=C, fit_intercept=False, max_iter=400).fit(Xs[a], y[a]); acc.append((clf.predict(Xs[b]) == y[b]).mean())
            if best is None or np.mean(acc) > best[1]: best = (C, float(np.mean(acc)))
        clf = LogisticRegression(C=best[0], fit_intercept=False, max_iter=400).fit(Xs, y)
        raw = ((XF[:, li] - mu) / sd) @ clf.coef_[0]; pick = {i: 0 if r > 0 else 1 for i, r in zip(fid, raw) if i in Q}
        row = f"  probe layer {lay:2d}{'*' if lay == bl else ' '} |"
        for st in SETS:
            s = summary(pick, st); J[name]["probe"][f"{lay}|{st}"] = s
            if s: row += f" {st} acc {s['acc']:5.1f}" + (f" (higher-risk {s['risk']:4.1f}%)" if "risk" in s else "") + " |"
        L(row)
L("\n(* = layer chosen by grouped CV on training entities in p11; chance 50; effect-modification reference 'pick the lower-risk group' = 88.4)")
tag = "_".join(names); json.dump(J, open(H + f"out/probe_far_{tag}.json", "w"), indent=1); open(H + f"out/probe_far_{tag}.txt", "w").write("\n".join(lines) + "\n")
