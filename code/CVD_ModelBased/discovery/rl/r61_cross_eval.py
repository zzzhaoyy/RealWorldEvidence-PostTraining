#!/usr/bin/env python3
"""Entity-versus-entity questions — closed-book answers of a local model (base or base + LoRA) on one split; saves the predictions only (the report is r62_cross_report.py).
Usage: JUDGE_Q=judge_questions_x.json CUDA_VISIBLE_DEVICES=0 python rl/r61_cross_eval.py --name base --split test [--adapter DIR]  ->  out/rl/judgex_<name>_<split>.json"""
import sys, os, json, argparse, re, collections
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); os.environ.setdefault("JUDGE_Q", "judge_questions_x.json")
import judgeenv as J
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--split", default="test"); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--adapter", default=""); ap.add_argument("--bs", type=int, default=48); a = ap.parse_args()
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"; m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
if a.adapter:
    from peft import PeftModel
    m = PeftModel.from_pretrained(m, a.adapter)
m.eval(); qs = J.questions(a.split); out = []
for i in range(0, len(qs), a.bs):
    ps = [tok.apply_chat_template(J.prompt(q), tokenize=False, add_generation_prompt=True) for q in qs[i:i + a.bs]]; enc = tok(ps, return_tensors="pt", padding=True).to(0)
    with torch.no_grad(): o = m.generate(**enc, max_new_tokens=3, do_sample=False, pad_token_id=tok.pad_token_id)
    out += tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
pred = [("ABC".index(g.group(0)) if (g := re.search(r"[ABC]", x.upper())) else -1) for x in out]; gold = [q["gold"] for q in qs]
json.dump(dict(name=a.name, split=a.split, qids=[q["qid"] for q in qs], pred=pred), open(J.OUT + f"judgex_{a.name}_{a.split}.json", "w"))
print(f"  {a.name} {a.split}: n={len(qs)} accuracy {100 * sum(p == g for p, g in zip(pred, gold)) / len(qs):.1f}% | answers {dict(collections.Counter(pred))} | gold {dict(collections.Counter(gold))}")
