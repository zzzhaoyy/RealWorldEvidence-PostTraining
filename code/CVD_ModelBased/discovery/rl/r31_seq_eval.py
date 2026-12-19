#!/usr/bin/env python3
"""RL trial v3 — roll out a local model (base, or base + LoRA) on the sequential task with greedy decoding.
  adaptive (default): one query at a time, each prompt shows the scores seen so far
  --static          : the model names all its queries at once, before seeing any score (same model, no feedback) -> what seeing results is worth
Usage: CUDA_VISIBLE_DEVICES=0 python rl/r31_seq_eval.py --name base --split val [--adapter DIR] [--model DIR] [--static] [--menus 4]
Writes out/rl/seq_<name>[_static]_<split>.json; invalid replies are replaced by a random unqueried target and counted."""
import sys, os, json, argparse, time, random, re
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import seqenv as E
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--split", default="val"); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--adapter", default="")
ap.add_argument("--menus", type=int, default=4); ap.add_argument("--bs", type=int, default=48); ap.add_argument("--static", action="store_true"); a = ap.parse_args()
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"; model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval()
def gen(msgs, n):
    out = []
    for i in range(0, len(msgs), a.bs):
        ps = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs[i:i + a.bs]]; enc = tok(ps, return_tensors="pt", padding=True).to(0)
        with torch.no_grad(): o = model.generate(**enc, max_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return out
tasks = E.make_tasks(a.split, a.menus, seed=100); t0 = time.time(); rnd = random.Random(0); seen = [[] for _ in tasks]; bad = 0
if a.static:
    ms = []
    for t in tasks:
        m = E.prompt(t, []); m[1]["content"] = m[1]["content"].rsplit("\n\nQueried so far:", 1)[0] + f"\n\nYou must name all {E.B} queries now, before seeing any score. Reply with ONLY a JSON list of {E.B} different target numbers."; ms.append(m)
    for k, x in enumerate(gen(ms, 48)):
        for s in re.findall(r"\d+", x):
            i = int(s) - 1
            if 0 <= i < len(tasks[k]["target"]) and i not in seen[k] and len(seen[k]) < E.B: seen[k].append(i)
        while len(seen[k]) < E.B: bad += 1; seen[k].append(rnd.choice([i for i in range(len(tasks[k]["target"])) if i not in seen[k]]))
else:
    for step in range(E.B):
        outs = gen([E.prompt(t, s) for t, s in zip(tasks, seen)], 6)
        for k, x in enumerate(outs):
            i = E.parse(x, tasks[k], seen[k])
            if i is None: bad += 1; i = rnd.choice([j for j in range(len(tasks[k]["target"])) if j not in seen[k]])
            seen[k].append(i)
val = [float(sum(t["r"][i] for i in s)) for t, s in zip(tasks, seen)]; cl = [t["cluster"] for t in tasks]; name = a.name + ("_static" if a.static else "")
json.dump(dict(name=name, split=a.split, tids=[t["tid"] for t in tasks], clusters=cl, kinds=[t["kind"] for t in tasks], values=val, picks=seen, invalid=bad), open(E.OUT + f"seq_{name}_{a.split}.json", "w"))
print(f"{name} on {a.split}: {len(tasks)} episodes, {time.time() - t0:.0f}s | mean return {np.mean(val):.2f} | invalid replies {bad} of {len(tasks) * E.B}")
rf = E.OUT + f"seq_refs_{a.split}.json"
if os.path.exists(rf):
    R = json.load(open(rf)); assert R["tids"] == [t["tid"] for t in tasks]
    for k, v in R["values"].items():
        d, lo, hi = E.boot(val, v, cl); print(f"   vs {k:15s} ({np.mean(v):5.2f}): {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    print("   by kind: " + " | ".join(f"{kd} {np.mean([v for v, t in zip(val, tasks) if t['kind'] == kd]):.2f} (random {np.mean([v for v, t in zip(R['values']['random'], tasks) if t['kind'] == kd]):.2f}, see-all {np.mean([v for v, t in zip(R['values']['see_all_D'], tasks) if t['kind'] == kd]):.2f})" for kd in ("cond", "gene")))
