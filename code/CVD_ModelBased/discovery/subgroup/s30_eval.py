#!/usr/bin/env python3
"""Deeper questions, step 3 — answers of a local model (base or base + LoRA) on the effect-modification questions, scored in both orders of the two groups so that the answer does not depend on position.
Usage: CUDA_VISIBLE_DEVICES=0 python subgroup/s30_eval.py --name base|<label> [--adapter DIR] [--split test]  ->  out/subgroup/order_<name>__<split>.json"""
import sys, os, json, argparse
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import subenv as E
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--adapter", default=""); ap.add_argument("--split", default="test"); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--bs", type=int, default=64); a = ap.parse_args()
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"; m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
if a.adapter:
    from peft import PeftModel
    m = PeftModel.from_pretrained(m, a.adapter)
m.eval(); LET = [[tok.encode(x, add_special_tokens=False)[0] for x in (c, " " + c)] for c in "ABC"]
def scores(qs):
    ps = [tok.apply_chat_template(E.prompt(q), tokenize=False, add_generation_prompt=True) for q in qs]; order = sorted(range(len(ps)), key=lambda i: len(ps[i])); out = np.zeros((len(ps), 3), np.float32)
    for i in range(0, len(order), a.bs):
        ix = order[i:i + a.bs]; enc = tok([ps[j] for j in ix], return_tensors="pt", padding=True).to(0)
        with torch.no_grad(): lp = torch.log_softmax(m(**enc).logits[:, -1].float(), -1)
        out[ix] = torch.stack([lp[:, ids].max(1).values for ids in LET], 1).cpu().numpy()
    return out
for split in a.split.split(","):
    qs = E.questions(split); sw = [dict(q, options=[q["options"][1], q["options"][0], q["options"][2]]) for q in qs]; s0 = scores(qs); s1 = scores(sw); g = np.array([q["gold"] for q in qs]); p0 = s0.argmax(1); p1 = np.array([1, 0, 2])[s1.argmax(1)]; free = (s0 + s1[:, [1, 0, 2]]).argmax(1)
    json.dump(dict(name=a.name, split=split, qids=[q["qid"] for q in qs], s_orig=s0.tolist(), s_swap=s1.tolist(), pred_orig=p0.tolist(), pred_swap=p1.tolist(), pred_free=free.tolist()), open(E.OUT + f"order_{a.name}__{split}.json", "w"))
    print(f"  {a.name:10s} {split}: n={len(qs)} | original order {100 * (p0 == g).mean():.1f} | swapped {100 * (p1 == g).mean():.1f} | position-free {100 * (free == g).mean():.1f} | same option in both orders {100 * (p0 == p1).mean():.1f}% | answers {np.bincount(free, minlength=3).tolist()} truth {np.bincount(g, minlength=3).tolist()}", flush=True)
