#!/usr/bin/env python3
"""RL feasibility trial — evaluate a policy (base model, or base + LoRA adapter) on the offline tasks of a split with greedy decoding.
Usage: CUDA_VISIBLE_DEVICES=0 python rl/r04_eval.py --name base --split test [--model <dir>] [--adapter <dir>] [--menus 6]
Writes out/rl/eval_<name>_<split>.json and prints the comparison with the model-free baselines (same tasks: seed 100)."""
import sys, os, json, argparse, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rlenv2 as R
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--split", default="val"); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--adapter", default="")
ap.add_argument("--menus", type=int, default=6); ap.add_argument("--bs", type=int, default=24); a = ap.parse_args()
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"; model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map={"": 0})
if a.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter)
model.eval(); tasks = R.make_tasks(a.split, a.menus, seed=100); texts = []; t0 = time.time()
for i in range(0, len(tasks), a.bs):
    ps = [tok.apply_chat_template(t["prompt"], tokenize=False, add_generation_prompt=True) for t in tasks[i:i + a.bs]]; enc = tok(ps, return_tensors="pt", padding=True).to(0)
    with torch.no_grad(): out = model.generate(**enc, max_new_tokens=40, do_sample=False, pad_token_id=tok.pad_token_id)
    texts += tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
val = [R.reward(x, t["menu"]) for x, t in zip(texts, tasks)]; picks = [R.parse(x, t["menu"]) for x, t in zip(texts, tasks)]; cl = [t["cluster"] for t in tasks]
res = dict(name=a.name, split=a.split, model=a.model, adapter=a.adapter, tids=[t["tid"] for t in tasks], clusters=cl, values=val, texts=texts, n_picks=[len(p) if p is not None else -1 for p in picks])
res["fams"] = [t["fam"] for t in tasks]; json.dump(res, open(R.OUT + f"eval_{R.TAG}{a.name}_{a.split}.json", "w"))
full = float(np.mean([R.complete(x, t["menu"]) for x, t in zip(texts, tasks)]))
print(f"{a.name} on {a.split}: {len(tasks)} tasks, {time.time() - t0:.0f}s | mean episode reward {np.mean(val):.3f} | complete lists {100 * full:.1f}% | example: {texts[0][:80]!r}")
bf = R.OUT + f"baselines_{R.TAG}{a.split}.json"
if os.path.exists(bf):
    B = json.load(open(bf)); assert B["tids"] == res["tids"]
    for k, v in B["values"].items():
        d, lo, hi = R.boot(val, v, cl); print(f"   vs {k:18s} ({np.mean(v):5.2f}): {d:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    fams = sorted(set(res["fams"])); print("   by family (policy | random | ridge | oracle): " + "  ".join(f"{f} {np.mean([val[i] for i in range(len(val)) if res['fams'][i] == f]):.2f}|{np.mean([B['values']['random'][i] for i in range(len(val)) if res['fams'][i] == f]):.2f}|{np.mean([B['values']['text_ridge'][i] for i in range(len(val)) if res['fams'][i] == f]):.2f}|{np.mean([B['values']['oracle'][i] for i in range(len(val)) if res['fams'][i] == f]):.2f}" for f in fams))
