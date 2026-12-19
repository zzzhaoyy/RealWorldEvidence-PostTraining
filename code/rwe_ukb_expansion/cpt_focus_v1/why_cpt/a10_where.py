#!/usr/bin/env python3
"""Why does CPT help so little? Part 1, CPU only: where CPT gains, loses or does nothing, on the frozen test questions, from the saved per-question answers.
Methods (answers are position-free, both option orders):
  base      untrained Qwen2.5-7B-Instruct
  CPT       the eight CPT-only runs of the scaling experiment (small / medium / full / broad x seed 0 / 1), each 2,139 steps
  SFT       the two direct-SFT runs (no CPT)
  CPT+SFT   the eight CPT-then-SFT runs
Reference without a model ('typical'): the option that is usually stronger, ignoring the anchor of the question
  UKB: kgx 'mf_blind' answers (target statistics of the training entities only)
  MIMIC: median |log ratio| in fold D of the option over all other conditions (outside the anchor's cluster)
Output: why_cpt/a10_where.json, a10_where.txt"""
import json, os, collections, glob
import numpy as np
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; OUT = B + "cpt_focus_v1/why_cpt/"; os.makedirs(OUT, exist_ok=True)
RUNS = {"base": [B + "runs/base/eval_base"], "SFT": [B + f"runs/no_cpt_sft_seed{s}/eval_sft" for s in (0, 1)],
        "CPT": [B + f"runs/cpt_small_seed{s}/eval_cpt" for s in (0, 1)] + [B + f"composite_fix_v3/training/runs/cpt_{k}_seed{s}/eval_cpt" for k in ("medium", "full", "broad") for s in (0, 1)],
        "CPT+SFT": [B + f"runs/cpt_small_seed{s}/eval_sft" for s in (0, 1)] + [B + f"composite_fix_v3/training/runs/cpt_{k}_seed{s}/eval_sft" for k in ("medium", "full", "broad") for s in (0, 1)]}
Q = {q["id"]: q for q in json.load(open(B + "data/eval_questions.json"))}
FILES = ["ukb__test__within", "ukb__test__cross", "mimic__test__within", "mimic__test__cross", "mimic__seen__within", "mimic__seen__cross", "mimic__rev_test__rev"]
P = collections.defaultdict(dict)       # P[file][method] = array (runs x questions) of answers
IDS = {}
for f in FILES:
    for m, dirs in RUNS.items():
        rows = []
        for d in dirs:
            x = json.load(open(f"{d}/{f}.json")); IDS.setdefault(f, x["ids"]); assert x["ids"] == IDS[f]; rows.append(x["pred_free"])
        P[f][m] = np.array(rows)
G = {f: np.array([Q[i]["gold"] for i in IDS[f]]) for f in FILES}
# ---------- 'typical' reference
TYP = {}
KX = "/path/to/workspace/CVD_ModelBased/discovery/out/kgx/"
for form in ("within", "cross"):
    d = json.load(open(KX + f"pred_mf_blind__mf__{form}__test.json")); m = dict(zip(d["qids"], d["pred"])); TYP[f"ukb__test__{form}"] = np.array([m[Q[i]["qid"]] for i in IDS[f"ukb__test__{form}"]])
MG = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/mimic/grid.json")); SP = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/mimic/split.json")); cache = {}
def med(kind, node, role, skip):
    k = (kind, node, role, skip)
    if k not in cache:
        if role == "t": v = [abs(MG[kind][e][node]["D"][0]) for e in MG[kind] if node in MG[kind][e] and "D" in MG[kind][e][node] and SP[e]["cluster"] != skip]
        else: v = [abs(c["D"][0]) for t, c in MG[kind].get(node, {}).items() if "D" in c and (t not in SP or SP[t]["cluster"] != skip)]
        cache[k] = float(np.median(v)) if v else 0.0
    return cache[k]
def mtyp(q):
    parts = q["qid"].split("|"); kind = parts[2]; kk = "CRS" if kind == "MRT" else kind
    if parts[1] == "W": e, a, b = parts[3], parts[4], parts[5]; return 0 if med(kk, a, "t", SP[e]["cluster"]) >= med(kk, b, "t", SP[e]["cluster"]) else 1
    t, a, b = parts[3], parts[4], parts[5]; sk = SP[t]["cluster"] if t in SP else ""; return 0 if med(kk, a, "e", sk) >= med(kk, b, "e", sk) else 1
for f in FILES:
    if f.startswith("mimic"): TYP[f] = np.array([mtyp(Q[i]) for i in IDS[f]])
lines = []
def L(s=""): print(s); lines.append(s)
R = {}
def acc(m, f, mask): return 100 * (P[f][m][:, mask] == G[f][mask]).mean()
def fam(f, i): q = Q[i]; return q["family"]
for f in FILES:
    g = G[f]; ids = IDS[f]; n = len(g); typ = TYP[f]; R[f] = {}
    L(f"\n===== {f}: {n} questions | gold A/B/none {np.bincount(g, minlength=3).tolist()}")
    L(f"  {'group':34s} {'n':>5s} {'base':>6s} {'CPT':>6s} {'SFT':>6s} {'CPT+SFT':>8s} | {'CPT-base':>8s} {'SFT-base':>8s} {'typical':>8s}")
    groups = [("all", np.ones(n, bool)), ("gold = a direction", g != 2), ("gold = no clear difference", g == 2), ("typical answer right", typ == g), ("typical answer wrong", typ != g)]
    for fm in sorted({fam(f, i) for i in ids}): groups.append((f"family {fm}", np.array([fam(f, i) == fm for i in ids])))
    for name, mask in groups:
        if mask.sum() < 20: continue
        a = {m: acc(m, f, mask) for m in RUNS}; t = 100 * (typ == g)[mask].mean(); R[f][name] = dict(n=int(mask.sum()), typical=t, **a)
        L(f"  {name:34s} {int(mask.sum()):5d} {a['base']:6.1f} {a['CPT']:6.1f} {a['SFT']:6.1f} {a['CPT+SFT']:8.1f} | {a['CPT'] - a['base']:+8.1f} {a['SFT'] - a['base']:+8.1f} {t:8.1f}")
    # answer habits and agreement with the typical answer
    for m in RUNS:
        pr = P[f][m]; L(f"  {m:8s}: answers 'no clear difference' {100 * (pr == 2).mean():5.1f}% (truth {100 * (g == 2).mean():.1f}%) | agrees with the typical answer {100 * (pr == typ).mean():5.1f}% | same answer in all runs of this method {100 * (pr == pr[0]).all(0).mean():5.1f}%")
    # robust per-question changes base -> CPT (8 runs)
    b = P[f]["base"][0] == g; c = (P[f]["CPT"] == g).sum(0)
    gain = (~b) & (c >= 6); loss = b & (c <= 2); R[f]["robust_gain"] = int(gain.sum()); R[f]["robust_loss"] = int(loss.sum())
    L(f"  base wrong -> right in >= 6 of 8 CPT runs: {int(gain.sum())} ({100 * gain.mean():.1f}%) | base right -> wrong in >= 6 of 8: {int(loss.sum())} ({100 * loss.mean():.1f}%) | of the robust gains, typical answer right {100 * (typ == g)[gain].mean() if gain.any() else 0:.0f}% | of the robust losses, typical answer right {100 * (typ == g)[loss].mean() if loss.any() else 0:.0f}%")
    s = (P[f]["SFT"] == g).sum(0); sg = (~b) & (s == 2); sl = b & (s == 0)
    L(f"  base wrong -> right in both SFT runs: {int(sg.sum())} ({100 * sg.mean():.1f}%) | base right -> wrong in both: {int(sl.sum())} ({100 * sl.mean():.1f}%) | of the SFT gains, typical answer right {100 * (typ == g)[sg].mean() if sg.any() else 0:.0f}%")
json.dump(R, open(OUT + "a10_where.json", "w"), indent=1); open(OUT + "a10_where.txt", "w").write("\n".join(lines))
