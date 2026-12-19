#!/usr/bin/env python3
"""Why does CPT help so little? Part 1b, CPU only: what changes with longer CPT (focus runs, validation questions = entities never in the CPT text),
by family and answer type, pooled over the six lr=1e-4 trajectories, plus the two recall probes (training facts closed-book; the same facts with the
evidence shown). Untrained model from runs/base/eval_base and why_cpt/runs/base_probe.  Output: a11_steps.txt / .json"""
import json, glob, re, collections, os
import numpy as np
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; R = B + "cpt_focus_v1/"; OUT = R + "why_cpt/"
V = {q["id"]: q for q in json.load(open(R + "validation_questions.json"))}
KX = "/path/to/workspace/CVD_ModelBased/discovery/out/kgx/"; TYP = {}
for form in ("within", "cross"): d = json.load(open(KX + f"pred_mf_blind__mf__{form}__val.json")); TYP.update({("ukb", form, q): p for q, p in zip(d["qids"], d["pred"])})
def runs():
    out = collections.defaultdict(list)
    for f in glob.glob(R + "opportunistic_v2/evaluations/*/step_*/validation") + glob.glob(R + "full_load_v1/trajectories/*/evaluations/step_*/validation"):
        if ".interrupted" in f or "low_lr" in f or not os.path.exists(f + "/../summary.json"): continue
        out[int(re.search(r"step_(\d+)", f).group(1))].append(f)
    out[0] = [B + "runs/base/eval_base"]; return out
lines = []; J = {}
def L(s=""): print(s); lines.append(s)
for g in ("ukb__val__within", "ukb__val__cross", "mimic__val__within", "mimic__val__cross"):
    L(f"\n===== {g}"); res = {}
    for step, dirs in sorted(runs().items()):
        acc = collections.defaultdict(list); none = []; agree = []
        for d in dirs:
            x = json.load(open(f"{d}/{g}.json")); gold = np.array(x["gold"]); p = np.array(x["pred_free"]); fams = np.array([V[i]["family"] for i in x["ids"]])
            acc["all"].append((p == gold).mean()); acc["direction"].append((p == gold)[gold != 2].mean()); none.append((p == 2).mean())
            if (gold == 2).any(): acc["none"].append((p == gold)[gold == 2].mean())
            for f in sorted(set(fams)): acc[f].append((p == gold)[fams == f].mean())
            if g.startswith("ukb"):
                t = np.array([TYP.get(("ukb", g.split("__")[2], V[i]["qid"]), -1) for i in x["ids"]]); agree.append((p == t)[t >= 0].mean())
        res[step] = {k: 100 * float(np.mean(v)) for k, v in acc.items()}; res[step]["answers_none"] = 100 * float(np.mean(none)); res[step]["runs"] = len(dirs)
        if agree: res[step]["agree_typical"] = 100 * float(np.mean(agree))
    keys = [k for k in res[0] if k != "runs"]
    L("  " + f"{'':16s}" + "".join(f"{('base' if s == 0 else 'step ' + str(s)):>12s}" for s in sorted(res)))
    for k in keys: L("  " + f"{k:16s}" + "".join(f"{res[s].get(k, float('nan')):12.1f}" for s in sorted(res)))
    L("  " + f"{'runs pooled':16s}" + "".join(f"{res[s]['runs']:12d}" for s in sorted(res))); J[g] = res
# probes
L("\n===== recall probes on TRAINING facts (UKB, 3 options, chance 33%): closed-book vs evidence shown; mean over trajectories")
pr = collections.defaultdict(lambda: collections.defaultdict(list))
for f in glob.glob(R + "opportunistic_v2/evaluations/*/step_*/probes/summary.json") + glob.glob(R + "full_load_v1/trajectories/*/evaluations/step_*/probes/summary.json"):
    if ".interrupted" in f: continue
    lr = "low lr 1e-5" if "low_lr" in f else "lr 1e-4"; s = int(re.search(r"step_(\d+)", f).group(1)); gr = json.load(open(f))["groups"]
    pr[lr][s].append(({k: v["accuracy_percent"] for k, v in gr.items()}))
gb = json.load(open(OUT + "runs/base_probe/summary.json"))["groups"]; base = {k: v["accuracy_percent"] for k, v in gb.items()}
def row(d): return np.mean([d["ukb__common__closed_neutral"], d["ukb__extras__closed_neutral"]]), np.mean([d["ukb__common__closed_alternate"], d["ukb__extras__closed_alternate"]]), np.mean([d["ukb__common__evidence"], d["ukb__extras__evidence"]])
L(f"  {'untrained':22s} closed {row(base)[0]:5.1f} | closed, reworded {row(base)[1]:5.1f} | evidence shown {row(base)[2]:5.1f}")
for lr in ("lr 1e-4", "low lr 1e-5"):
    for s in sorted(pr[lr]):
        r = np.mean([row(d) for d in pr[lr][s]], 0); L(f"  {lr + ', step ' + str(s):22s} closed {r[0]:5.1f} | closed, reworded {r[1]:5.1f} | evidence shown {r[2]:5.1f}   ({len(pr[lr][s])} runs)")
json.dump(J, open(OUT + "a11_steps.json", "w"), indent=1); open(OUT + "a11_steps.txt", "w").write("\n".join(lines))
