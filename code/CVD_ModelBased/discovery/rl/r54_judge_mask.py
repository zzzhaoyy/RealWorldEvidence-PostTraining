#!/usr/bin/env python3
"""Judgement task — does the trained model USE the identity of the entity? The same test questions are asked with the entity's name removed ("[hidden]").
If accuracy stays the same, the answers come from the two options alone (regularities about targets); the drop is the part that needs to know which entity it is.
Usage: CUDA_VISIBLE_DEVICES=0 python rl/r54_judge_mask.py [split=test]"""
import sys, os, json, re, collections
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import judgeenv as J
split = sys.argv[1] if len(sys.argv) > 1 else "test"; MODEL = "/path/to/scratch/models/Qwen2.5-7B-Instruct"; T2 = json.load(open(J.OUT + "table2.json")); GENE = json.load(open(J.OUT + "gene.json")); qs = J.questions(split)
def masked(q):
    e = T2[q["pid"]]["entity"]; t = q["question"]
    for s in (f"genetic variant {e} (gene {GENE.get(e, '')})", f"genetic variant {e}", f"drug class {e}", f"condition {e}"): t = t.replace(s, s.split(" " + e)[0] + " [hidden]")
    assert e not in t, (e, t); return dict(q, question=t)
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
def run(adapter, Q):
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0})
    if adapter: m = PeftModel.from_pretrained(m, adapter)
    m.eval(); out = []
    for i in range(0, len(Q), 48):
        ps = [tok.apply_chat_template(J.prompt(q), tokenize=False, add_generation_prompt=True) for q in Q[i:i + 48]]; enc = tok(ps, return_tensors="pt", padding=True).to(0)
        with torch.no_grad(): o = m.generate(**enc, max_new_tokens=3, do_sample=False, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    del m; torch.cuda.empty_cache(); return [("ABC".index(g.group(0)) if (g := re.search(r"[ABC]", x.upper())) else -1) for x in out]
mq = [masked(q) for q in qs]; print("example:", mq[0]["question"][:160])
res = dict(trained_named=json.load(open(J.OUT + f"judge_sft_{split}.json"))["pred"], trained_hidden=run(J.OUT + "judge_sft/adapter", mq), base_named=json.load(open(J.OUT + f"judge_base_{split}.json"))["pred"], base_hidden=run("", mq))
json.dump(res, open(J.OUT + f"judge_mask_{split}.json", "w")); typ = J.typical_baseline()(qs)
print(f"== {split}: {len(qs)} questions"); print("  " + J.report("entity-blind statistics", qs, typ))
for n in ("base_named", "base_hidden", "trained_named", "trained_hidden"): print("  " + J.report(n, qs, res[n], ref=res["trained_named"] if n == "trained_hidden" else None))
g = np.array([q["gold"] for q in qs]); a, b = np.array(res["trained_named"]), np.array(res["trained_hidden"]); print(f"  trained model gives the same answer with and without the entity's name in {100 * (a == b).mean():.1f}% of questions")
