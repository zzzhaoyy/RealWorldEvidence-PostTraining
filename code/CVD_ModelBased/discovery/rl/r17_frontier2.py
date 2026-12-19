#!/usr/bin/env python3
"""RL feasibility trial — a frontier model, untrained, on the same offline tasks (reference line). The prompt holds only the entity and the hypothesis texts: no data.
Usage: python rl/r07_frontier.py [model=opus] [split=val] [menus=6] [workers=5]  ->  out/rl/eval_<model>_<split>.json (resumable)"""
import sys, os, json, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, "/path/to/cli_helpers")
import rlenv2 as R, claude_clean as cc
model = sys.argv[1] if len(sys.argv) > 1 else "opus"; split = sys.argv[2] if len(sys.argv) > 2 else "val"; NM = int(sys.argv[3]) if len(sys.argv) > 3 else 6; W = int(sys.argv[4]) if len(sys.argv) > 4 else 5
tasks = R.make_tasks(split, NM, seed=100); keep = list(range(len(tasks))); cache = R.OUT + f"frontier_{R.TAG}{model}_{split}.jsonl"; done = {}
if os.path.exists(cache):
    for l in open(cache):
        try: x = json.loads(l); done[x["tid"]] = x["text"]
        except Exception: pass
def one(i):
    t = tasks[i]
    if t["tid"] in done: return
    p = t["prompt"][0]["content"] + "\n\n" + t["prompt"][1]["content"]
    for k in range(3):
        try: o = cc.call(p, model, timeout=300)
        except Exception as e: o = {"text": ""}
        if o.get("text") and R.parse(o["text"], t["menu"]) is not None:
            with open(cache, "a") as f: f.write(json.dumps(dict(tid=t["tid"], text=o["text"])) + "\n")
            done[t["tid"]] = o["text"]; return
        time.sleep(20 * (k + 1))
t0 = time.time()
with ThreadPoolExecutor(W) as ex: list(ex.map(one, keep))
ids = [i for i in keep if tasks[i]["tid"] in done]; val = [R.reward(done[tasks[i]["tid"]], tasks[i]["menu"]) for i in ids]; cl = [tasks[i]["cluster"] for i in ids]
print(f"{model} on {split}: {len(ids)}/{len(keep)} tasks answered, {time.time() - t0:.0f}s | mean episode reward {np.mean(val):.3f}")
B = json.load(open(R.OUT + f"baselines_{R.TAG}{split}.json")); pos = {t: j for j, t in enumerate(B["tids"])}
for k, v in B["values"].items():
    vv = [v[pos[tasks[i]["tid"]]] for i in ids]; d, lo, hi = R.boot(val, vv, cl); print(f"   vs {k:18s} ({np.mean(vv):5.2f}): {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
json.dump(dict(tids=[tasks[i]["tid"] for i in ids], values=val, clusters=cl, fams=[tasks[i]["fam"] for i in ids], texts=[done[tasks[i]["tid"]] for i in ids]), open(R.OUT + f"eval_{R.TAG}{model}_{split}.json", "w"))
fams = sorted(set(tasks[i]["fam"] for i in ids)); print("   by family (policy | random | oracle): " + "  ".join(f"{f} {np.mean([v for v, i in zip(val, ids) if tasks[i]['fam'] == f]):.2f}|{np.mean([B['values']['random'][pos[tasks[i]['tid']]] for i in ids if tasks[i]['fam'] == f]):.2f}|{np.mean([B['values']['oracle'][pos[tasks[i]['tid']]] for i in ids if tasks[i]['fam'] == f]):.2f}" for f in fams))
