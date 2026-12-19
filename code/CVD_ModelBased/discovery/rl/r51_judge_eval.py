#!/usr/bin/env python3
"""Judgement task — closed-book accuracy of a local model (base or base + LoRA) on the comparison questions of a split, next to the references that need no language model.
Usage: CUDA_VISIBLE_DEVICES=0 python rl/r51_judge_eval.py --name base --split val [--adapter DIR] [--n 0]  ->  out/rl/judge_<name>_<split>.json"""
import sys, os, json, argparse, re, random, collections
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import judgeenv as J
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--split", default="val"); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--adapter", default=""); ap.add_argument("--bs", type=int, default=48); ap.add_argument("--hidden", action="store_true"); a = ap.parse_args()
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"; m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
if a.adapter:
    from peft import PeftModel
    m = PeftModel.from_pretrained(m, a.adapter)
m.eval(); qs = J.questions(a.split); out = []
if a.hidden: qs = [J.masked(q) for q in qs]; a.name += "_hidden"
for i in range(0, len(qs), a.bs):
    ps = [tok.apply_chat_template(J.prompt(q), tokenize=False, add_generation_prompt=True) for q in qs[i:i + a.bs]]; enc = tok(ps, return_tensors="pt", padding=True).to(0)
    with torch.no_grad(): o = m.generate(**enc, max_new_tokens=3, do_sample=False, pad_token_id=tok.pad_token_id)
    out += tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
pred = [("ABC".index(g.group(0)) if (g := re.search(r"[ABC]", x.upper())) else -1) for x in out]
json.dump(dict(name=a.name, split=a.split, qids=[q["qid"] for q in qs], pred=pred), open(J.OUT + f"judge_{a.name}_{a.split}.json", "w"))
gold = [q["gold"] for q in qs]; maj = collections.Counter(q["gold"] for q in J.questions("train")).most_common(1)[0][0]; typ = J.typical_baseline()(qs)
print(f"== {a.split}: {len(qs)} questions, {len({q['pid'] for q in qs})} entities | answers given {dict(collections.Counter(pred))}")
print("  " + J.report("always the commonest", qs, [maj] * len(qs))); print("  " + J.report("typical for the targets", qs, typ)); print("  " + J.report(a.name, qs, pred, ref=typ))
