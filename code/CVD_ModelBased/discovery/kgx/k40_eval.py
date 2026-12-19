#!/usr/bin/env python3
"""KG bridge — answers of a local model (base or base + LoRA) on the two question sets, with a chosen kind of graph text in the prompt. Saves predictions only; the report is k50_report.py.
Usage: CUDA_VISIBLE_DEVICES=0 python kgx/k40_eval.py --name base --kg none|kg|shuffle [--adapter DIR] [--split test] [--sets within,cross]  ->  out/kgx/pred_<name>__<kg>__<set>__<split>.json"""
import sys, os, json, argparse, re, collections
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import kgenv as K
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--kg", default="none"); ap.add_argument("--split", default="test"); ap.add_argument("--sets", default="within,cross"); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--adapter", default=""); ap.add_argument("--bs", type=int, default=0); a = ap.parse_args()
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"; m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
if a.adapter:
    from peft import PeftModel
    m = PeftModel.from_pretrained(m, a.adapter)
m.eval(); bs = a.bs or (48 if a.kg == "none" else 32)
for kind in a.sets.split(","):
    qs = K.questions(kind, a.split); ps = [tok.apply_chat_template(K.prompt(q, a.kg), tokenize=False, add_generation_prompt=True) for q in qs]; order = sorted(range(len(ps)), key=lambda i: len(ps[i])); out = [None] * len(ps)
    for i in range(0, len(order), bs):
        ix = order[i:i + bs]; enc = tok([ps[j] for j in ix], return_tensors="pt", padding=True).to(0)
        with torch.no_grad(): o = m.generate(**enc, max_new_tokens=3, do_sample=False, pad_token_id=tok.pad_token_id)
        for j, t in zip(ix, tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)): out[j] = t
    pred = [("ABC".index(g.group(0)) if (g := re.search(r"[ABC]", x.upper())) else -1) for x in out]; gold = [q["gold"] for q in qs]
    json.dump(dict(name=a.name, kg=a.kg, set=kind, split=a.split, qids=[q["qid"] for q in qs], pred=pred), open(K.OUT + f"pred_{a.name}__{a.kg}__{kind}__{a.split}.json", "w"))
    print(f"  {a.name:10s} kg={a.kg:7s} {kind:6s} {a.split}: n={len(qs)} accuracy {100 * sum(p == g for p, g in zip(pred, gold)) / len(qs):.1f}% | answers {dict(collections.Counter(pred))}", flush=True)
