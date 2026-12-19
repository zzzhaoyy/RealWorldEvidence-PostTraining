#!/usr/bin/env python3
"""KG bridge — is part of the before/after gain only the removal of a habit of picking the first option?
Every test question is scored twice, with the two named options in the original order and swapped ('no clear difference' stays last). The scores of the letters A / B / C at the answer position are saved.
From them: accuracy in each order; a position-free answer (scores of the same option summed over the two orders); how often the model picks the same option in both orders.
Usage: CUDA_VISIBLE_DEVICES=0 python kgx/k42_order.py --name base|sft_none [--adapter DIR]  ->  out/kgx/order_<name>__<set>__test.json"""
import sys, os, json, argparse
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import kgenv as K
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--adapter", default=""); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--bs", type=int, default=64); a = ap.parse_args()
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"; m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
if a.adapter:
    from peft import PeftModel
    m = PeftModel.from_pretrained(m, a.adapter)
m.eval(); LET = [[tok.encode(x, add_special_tokens=False)[0] for x in (c, " " + c)] for c in "ABC"]
def scores(qs):
    ps = [tok.apply_chat_template(K.prompt(q, "none"), tokenize=False, add_generation_prompt=True) for q in qs]; order = sorted(range(len(ps)), key=lambda i: len(ps[i])); out = np.zeros((len(ps), 3), np.float32)
    for i in range(0, len(order), a.bs):
        ix = order[i:i + a.bs]; enc = tok([ps[j] for j in ix], return_tensors="pt", padding=True).to(0)
        with torch.no_grad(): lp = torch.log_softmax(m(**enc).logits[:, -1].float(), -1)
        out[ix] = torch.stack([lp[:, ids].max(1).values for ids in LET], 1).cpu().numpy()
    return out
for kind in ("within", "cross"):
    qs = K.questions(kind, "test"); sw = [dict(q, options=[q["options"][1], q["options"][0], q["options"][2]]) for q in qs]; s0 = scores(qs); s1 = scores(sw); g = np.array([q["gold"] for q in qs])
    p0 = s0.argmax(1); p1 = np.array([1, 0, 2])[s1.argmax(1)]; free = (s0 + s1[:, [1, 0, 2]]).argmax(1)
    json.dump(dict(name=a.name, set=kind, qids=[q["qid"] for q in qs], s_orig=s0.tolist(), s_swap=s1.tolist(), pred_orig=p0.tolist(), pred_swap=p1.tolist(), pred_free=free.tolist()), open(K.OUT + f"order_{a.name}__{kind}__test.json", "w"))
    print(f"  {a.name:9s} {kind:6s} n={len(qs)} | original order {100 * (p0 == g).mean():.1f} | swapped {100 * (p1 == g).mean():.1f} | position-free {100 * (free == g).mean():.1f} | same option in both orders {100 * (p0 == p1).mean():.1f}% | picks the FIRST listed option: original {100 * (s0.argmax(1) == 0).mean():.1f}%, swapped {100 * (s1.argmax(1) == 0).mean():.1f}% (truth: first is right in {100 * (g == 0).mean():.1f}% / {100 * (g == 1).mean():.1f}%)", flush=True)
