#!/usr/bin/env python3
"""Hidden-state probe, step 2 (2026-12-03). Is the answer about an UNSEEN entity already readable from the untrained model's hidden state, by a linear read-out
learned on the training entities alone?
Feature of a question: h(options as printed) - h(first two options exchanged) at the answer position of one layer (p10_probe_extract.py). Exchanging the two
options flips which printed letter is right, so the difference cancels what does not depend on the options' content and a probe without intercept is
antisymmetric by construction. Label: the printed option A is the verified answer (directional training questions only; 'no clear difference' left out).
Probe: logistic regression (L2), features standardised on the training rows; C chosen by grouped 3-fold cross-validation over training entities on the
training rows. Trained on UKB training questions, MIMIC training questions, or both; scored on the directional test questions of unseen entities with the same
two scores as the models: rank score (d30_latent.py; any blind strategy = 50) and pair-balanced accuracy of the sign (d25; blind = 50).
Compared with the model's own letter margins (out/<run>.json). Intervals: entity clusters resampled (d25 weights).
Usage: python p11_probe_fit.py base [sft_s0]  ->  out/probe_<name>.txt / .json"""
import json, sys, os, ast, collections, numpy as np
import d25_within_pair as P
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
H = P.H; B = os.path.dirname(os.path.dirname(H)) + "/"; CACHE = "/path/to/scratch/probe_cache/"
SETS = ["UKB one-entity", "UKB two-entity", "MIMIC one-entity", "MIMIC two-entity"]
def msgs(m): return ast.literal_eval(m) if isinstance(m, str) else m
TR = {r["id"]: r for r in json.load(open(B + "data/sft_joint.json"))}
def ent(r):
    e = ast.literal_eval(r["condition_entities"]) if isinstance(r.get("condition_entities"), str) else r.get("condition_entities")
    return r["cohort"] + ":" + (str(sorted(e)) if e else r["qid"].split("|")[0])
def orient(x):
    m = x["meta"]; first = str(m["pid"]) if "pid_b" in m else str(m["a"]); k = P.key(x); return 1.0 if first == k[1] else -1.0
def sides(co):
    Q = P.DATA[co]["Q"]; return [(a, b) if P.win(Q[a[0]]) == k[1] else (b, a) for k, (a, b) in P.DATA[co]["G"].items()]
def rank(m, co, w=None):
    num = den = 0.0
    for a, b in sides(co):
        wa = np.ones(len(a)) if w is None else w[a]; wb = np.ones(len(b)) if w is None else w[b]
        if wa.sum() == 0 or wb.sum() == 0: continue
        ma, mb = m[a][:, None], m[b][None, :]; cmp = (ma > mb) + 0.5 * (ma == mb); n = min(wa.sum(), wb.sum()); num += n * (wa[:, None] * wb[None, :] * cmp).sum() / (wa.sum() * wb.sum()); den += n
    return 100 * num / den if den else float("nan")
W = {co: list(P.weights(co)) for co in SETS}
def boot(co, f):
    v = [f(w) for w in W[co]]; return [float(f(None)), float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
def model_margin(run, co):
    d = json.load(open(H + f"out/{run}.json")); s = {i: v[0] - v[1] for i, v in zip(d["ids"], d["s0"])}; return np.array([s[x["id"]] * orient(x) for x in P.DATA[co]["Q"]])
names = sys.argv[1:] or ["base"]; J = {}; lines = []
def L(s=""): print(s, flush=True); lines.append(s)
for name in names:
    z = np.load(CACHE + name + ".npz"); ids = list(z["ids"]); part = z["part"]; LAY = list(z["layers"]); X = (z["h_orig"].astype(np.float32) - z["h_swap"].astype(np.float32))
    pos = {i: k for k, i in enumerate(ids) if True}; tr_ix = [k for k, (i, p) in enumerate(zip(ids, part)) if p == "train" and msgs(TR[i]["messages"])[-1]["content"] in "AB"]
    y = np.array([msgs(TR[ids[k]]["messages"])[-1]["content"] == "A" for k in tr_ix], int); grp = np.array([ent(TR[ids[k]]) for k in tr_ix]); coh = np.array([TR[ids[k]]["cohort"] for k in tr_ix])
    te_pos = {i: k for k, (i, p) in enumerate(zip(ids, part)) if p == "test"}
    L(f"\n=== {name}: {len(tr_ix)} directional training questions (UKB {int((coh == 'ukb').sum())}, MIMIC {int((coh == 'mimic').sum())}); layers {LAY}")
    J[name] = dict(layers=[int(l) for l in LAY], cv={}, test={}, diff={})
    for train_on in ("both", "ukb", "mimic"):
        sel = np.ones(len(tr_ix), bool) if train_on == "both" else coh == train_on
        for li, lay in enumerate(LAY):
            Xt = X[tr_ix][sel][:, li]; mu, sd = Xt.mean(0), Xt.std(0) + 1e-3; Xs = (Xt - mu) / sd; yt = y[sel]; gt = grp[sel]
            best = None
            for C in (1e-3, 1e-2, 1e-1):
                acc = []
                for a, b in GroupKFold(3).split(Xs, yt, gt):
                    clf = LogisticRegression(C=C, fit_intercept=False, max_iter=400).fit(Xs[a], yt[a]); acc.append((clf.predict(Xs[b]) == yt[b]).mean())
                if best is None or np.mean(acc) > best[1]: best = (C, float(np.mean(acc)))
            clf = LogisticRegression(C=best[0], fit_intercept=False, max_iter=400).fit(Xs, yt); J[name]["cv"][f"{train_on}|{lay}"] = best
            row = f"  probe on {train_on:5s} layer {lay:2d} (C {best[0]:g}, grouped CV acc {100 * best[1]:.1f}) |"
            for co in SETS:
                Q = P.DATA[co]["Q"]; F = (X[[te_pos[x["id"]] for x in Q], li] - mu) / sd; m = (F @ clf.coef_[0]) * np.array([orient(x) for x in Q])
                raw = F @ clf.coef_[0]; v = np.array([float((0 if r > 0 else 1) == x["gold"]) for r, x in zip(raw, Q)])
                r, b = rank(m, co), P.bal(v, P.DATA[co]["G"]); J[name]["test"][f"{train_on}|{lay}|{co}"] = dict(rank=r, bal=b, fc=100 * v.mean()); row += f" {co[:5]}{co.split()[-1][:3]} rank {r:5.1f} bal {b:5.1f} |"
                J[name].setdefault("_m", {})[f"{train_on}|{lay}|{co}"] = (m, v)
            L(row)
    # the model itself, and the best probe layer (chosen on the grouped CV of the 'both' probe, not on the test) against the model
    bl = max(LAY, key=lambda l: J[name]["cv"][f"both|{l}"][1]); J[name]["best_layer"] = int(bl); L(f"  layer chosen by cross-validation on training entities: {bl}")
    run = name
    for co in SETS:
        mm = model_margin(run, co); vm = P.one(run, co); m, v = J[name]["_m"][f"both|{bl}|{co}"]
        J[name]["test"][f"model|{co}"] = dict(rank=rank(mm, co), bal=P.bal(vm, P.DATA[co]["G"]))
        J[name]["diff"][f"rank probe-model|{co}"] = boot(co, lambda w: rank(m, co, w) - rank(mm, co, w)); J[name]["diff"][f"bal probe-model|{co}"] = boot(co, lambda w: P.bal(v, P.DATA[co]["G"], w) - P.bal(vm, P.DATA[co]["G"], w))
        L(f"  {co:18s} model's own letters: rank {J[name]['test'][f'model|{co}']['rank']:5.1f} bal {J[name]['test'][f'model|{co}']['bal']:5.1f} | probe (both, layer {bl}): rank {rank(m, co):5.1f} bal {P.bal(v, P.DATA[co]['G']):5.1f}"
          f" | probe - model: rank {J[name]['diff'][f'rank probe-model|{co}'][0]:+5.1f} [{J[name]['diff'][f'rank probe-model|{co}'][1]:+.1f}, {J[name]['diff'][f'rank probe-model|{co}'][2]:+.1f}]"
          f", bal {J[name]['diff'][f'bal probe-model|{co}'][0]:+5.1f} [{J[name]['diff'][f'bal probe-model|{co}'][1]:+.1f}, {J[name]['diff'][f'bal probe-model|{co}'][2]:+.1f}]")
    J[name].pop("_m")
open(H + f"out/probe_{'_'.join(names)}.txt", "w").write("\n".join(lines) + "\n"); json.dump(J, open(H + f"out/probe_{'_'.join(names)}.json", "w"), indent=1)
