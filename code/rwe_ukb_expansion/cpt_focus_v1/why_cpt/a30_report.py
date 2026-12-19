#!/usr/bin/env python3
"""Why does CPT help so little? Part 3: one table for every arm that has a finished test evaluation (missing arms are skipped).
Columns: test accuracy on UKB within / cross and MIMIC within / cross / reversal pairs (both answers of a pair right), MIMIC 'seen' (training conditions,
questions never trained on); and for UKB the accuracy split by answer type (a direction / no clear difference) and by whether the entity-blind 'typical'
answer is right. Values are means over the runs of an arm. Output: a30_report.txt / .json"""
import json, os, collections
import numpy as np
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; W = B + "cpt_focus_v1/why_cpt/"; H = B + "runs/focus2139_sft_rl/"
ARMS = [("untrained", [B + "runs/base/eval_base"]),
        ("CPT single effects, 2,139 steps (8 runs)", [B + f"runs/cpt_small_seed{s}/eval_cpt" for s in (0, 1)] + [B + f"composite_fix_v3/training/runs/cpt_{k}_seed{s}/eval_cpt" for k in ("medium", "full", "broad") for s in (0, 1)]),
        ("X1 SFT, labels shuffled", [W + "runs/X1_sft_labelshuffle/eval"]),
        ("X3b comparison text, fold-D answers", [W + "runs/X3b_cpt_compare_D/eval"]),
        ("X3 comparison text, verified answers", [W + "runs/X3_cpt_compare/eval"]),
        ("X7 SFT, fold-D answers", [W + "runs/X7_sft_D/eval"]),
        ("SFT, verified answers (2 seeds)", [B + f"runs/no_cpt_sft_seed{s}/eval_sft" for s in (0, 1)]),
        ("CPT (scaling) -> SFT (8 runs)", [B + f"runs/cpt_small_seed{s}/eval_sft" for s in (0, 1)] + [B + f"composite_fix_v3/training/runs/cpt_{k}_seed{s}/eval_sft" for k in ("medium", "full", "broad") for s in (0, 1)]),
        ("CPT focus 2139 -> SFT (2 seeds)", [H + f"seed{s}_natural/eval_sft" for s in (0, 1)]),
        ("SFT -> RL 100 steps (no CPT)", [H + "nocpt_seed0/eval_rl100"]),
        ("CPT focus 2139 -> SFT -> RL 100 steps (2 seeds)", [H + f"seed{s}_natural/eval_rl100" for s in (0, 1)])]
Q = {q["id"]: q for q in json.load(open(B + "data/eval_questions.json"))}
KX = "/path/to/workspace/CVD_ModelBased/discovery/out/kgx/"; TYP = {}
for form in ("within", "cross"): d = json.load(open(KX + f"pred_mf_blind__mf__{form}__test.json")); TYP[form] = dict(zip(d["qids"], d["pred"]))
def one(d, f):
    try: x = json.load(open(f"{d}/{f}.json"))
    except FileNotFoundError: return None
    g = np.array(x["gold"]); p = np.array(x["pred_free"]); r = dict(acc=100 * (p == g).mean())
    if f.startswith("ukb"):
        form = f.split("__")[2]; t = np.array([TYP[form][Q[i]["qid"]] for i in x["ids"]])
        r.update(direction=100 * (p == g)[g != 2].mean(), none=100 * (p == g)[g == 2].mean(), typ_right=100 * (p == g)[t == g].mean(), typ_wrong=100 * (p == g)[t != g].mean(), says_none=100 * (p == 2).mean())
    if f.endswith("__rev"):
        grp = collections.defaultdict(list)
        for k, i in enumerate(x["ids"]): grp[Q[i]["group"]].append(k)
        ok = p == g; r["pairs"] = 100 * np.mean([np.mean([ok[i] and ok[j] for i in ix if g[i] == 0 for j in ix if g[j] == 1]) for ix in grp.values()])
    return r
FILES = ["ukb__test__within", "ukb__test__cross", "mimic__test__within", "mimic__test__cross", "mimic__rev_test__rev", "mimic__seen__within", "mimic__seen__cross"]
res = {}
for name, dirs in ARMS:
    dirs = [d for d in dirs if os.path.exists(d + "/summary.json")]
    if not dirs: continue
    res[name] = {f: {k: float(np.mean([one(d, f)[k] for d in dirs])) for k in one(dirs[0], f)} for f in FILES}; res[name]["runs"] = len(dirs)
lines = []
def L(s=""): print(s); lines.append(s)
L(f"{'arm':44s} {'runs':>4s} | {'UKB w':>6s} {'UKB x':>6s} | {'MIM w':>6s} {'MIM x':>6s} {'pairs':>6s} | {'seen w':>6s} {'seen x':>6s}")
for n, r in res.items(): L(f"{n:44s} {r['runs']:4d} | {r['ukb__test__within']['acc']:6.1f} {r['ukb__test__cross']['acc']:6.1f} | {r['mimic__test__within']['acc']:6.1f} {r['mimic__test__cross']['acc']:6.1f} {r['mimic__rev_test__rev']['pairs']:6.1f} | {r['mimic__seen__within']['acc']:6.1f} {r['mimic__seen__cross']['acc']:6.1f}")
L("\nUKB test, split by answer type and by whether the entity-blind 'typical' answer is right (within | cross)")
L(f"{'arm':44s} | {'direction':>11s} {'none':>11s} {'typ right':>11s} {'typ wrong':>11s} {'says none':>11s}")
for n, r in res.items():
    w, c = r["ukb__test__within"], r["ukb__test__cross"]; L(f"{n:44s} | " + " ".join(f"{w[k]:5.1f}/{c[k]:5.1f}" for k in ("direction", "none", "typ_right", "typ_wrong", "says_none")))
json.dump(res, open(W + "a30_report.json", "w"), indent=1); open(W + "a30_report.txt", "w").write("\n".join(lines))
