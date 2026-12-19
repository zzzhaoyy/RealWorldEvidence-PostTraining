#!/usr/bin/env python3
"""RL trial v3 — a frontier model, untrained, on the sequential task (reference). The prompts hold target names and, after each query, that target's score: aggregates only.
Usage: python rl/r32_seq_frontier.py [model=opus] [split=val] [menus=4] [workers=5] [static]  ->  out/rl/seq_<model>[_static]_<split>.json (resumable per step)"""
import sys, os, json, time, random, re
from concurrent.futures import ThreadPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, "/path/to/cli_helpers")
import seqenv as E, claude_clean as cc
model = sys.argv[1] if len(sys.argv) > 1 else "opus"; split = sys.argv[2] if len(sys.argv) > 2 else "val"; NM = int(sys.argv[3]) if len(sys.argv) > 3 else 4; W = int(sys.argv[4]) if len(sys.argv) > 4 else 5; STATIC = len(sys.argv) > 5 and sys.argv[5] == "static"
name = model + ("_static" if STATIC else ""); tasks = E.make_tasks(split, NM, seed=100); cache = E.OUT + f"seqfrontier_{name}_{split}.jsonl"; done = {}
if os.path.exists(cache):
    for l in open(cache):
        try: x = json.loads(l); done[x["key"]] = x["text"]
        except Exception: pass
import threading; lock = threading.Lock()
def ask(key, msgs):
    if key in done: return done[key]
    p = msgs[0]["content"] + "\n\n" + msgs[1]["content"]
    for k in range(4):
        try: o = cc.call(p, model, timeout=300)
        except Exception: o = {"text": ""}
        if o.get("text") and re.search(r"\d", o["text"]):
            with lock:
                done[key] = o["text"]
                with open(cache, "a") as f: f.write(json.dumps(dict(key=key, text=o["text"])) + "\n")
            return o["text"]
        time.sleep(15 * (k + 1))
    return ""
def episode(t):
    rnd = random.Random(t["tid"]); seen = []; bad = 0
    if STATIC:
        m = E.prompt(t, []); m[1]["content"] = m[1]["content"].rsplit("\n\nQueried so far:", 1)[0] + f"\n\nYou must name all {E.B} queries now, before seeing any score. Reply with ONLY a JSON list of {E.B} different target numbers."
        for s in re.findall(r"\d+", ask(t["tid"] + "|static", m)):
            i = int(s) - 1
            if 0 <= i < len(t["target"]) and i not in seen and len(seen) < E.B: seen.append(i)
    else:
        for step in range(E.B):
            i = E.parse(ask(t["tid"] + "|" + ",".join(map(str, seen)), E.prompt(t, seen)), t, seen)
            if i is None: bad += 1; i = rnd.choice([j for j in range(len(t["target"])) if j not in seen])
            seen.append(i)
    while len(seen) < E.B: bad += 1; seen.append(rnd.choice([j for j in range(len(t["target"])) if j not in seen]))
    return seen, bad
t0 = time.time()
with ThreadPoolExecutor(W) as ex: res = list(ex.map(episode, tasks))
seen = [r[0] for r in res]; bad = sum(r[1] for r in res); val = [float(sum(t["r"][i] for i in s)) for t, s in zip(tasks, seen)]; cl = [t["cluster"] for t in tasks]
json.dump(dict(name=name, split=split, tids=[t["tid"] for t in tasks], clusters=cl, kinds=[t["kind"] for t in tasks], values=val, picks=seen, invalid=bad), open(E.OUT + f"seq_{name}_{split}.json", "w"))
print(f"{name} on {split}: {len(tasks)} episodes, {time.time() - t0:.0f}s | mean return {np.mean(val):.2f} | invalid replies {bad}")
rf = E.OUT + f"seq_refs_{split}.json"
if os.path.exists(rf):
    R = json.load(open(rf))
    for k, v in R["values"].items():
        d, lo, hi = E.boot(val, v, cl); print(f"   vs {k:15s} ({np.mean(v):5.2f}): {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    print("   by kind: " + " | ".join(f"{kd} {np.mean([v for v, t in zip(val, tasks) if t['kind'] == kd]):.2f} (random {np.mean([v for v, t in zip(R['values']['random'], tasks) if t['kind'] == kd]):.2f}, see-all {np.mean([v for v, t in zip(R['values']['see_all_D'], tasks) if t['kind'] == kd]):.2f})" for kd in ("cond", "gene")))
