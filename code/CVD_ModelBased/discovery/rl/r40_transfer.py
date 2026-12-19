#!/usr/bin/env python3
"""Does the training on the sequential exploration task change how well the model ANSWERS real-world-evidence questions it was never trained on?
Closed-book test on the RWE-Q v4 bank (604 comparison questions, three options, gold from held-out regions): base model versus the same model with a trained LoRA. No data access.
Usage: CUDA_VISIBLE_DEVICES=0 python rl/r40_transfer.py name=adapter_dir [name=adapter_dir ...]   (the base model is always run)"""
import sys, os, json, ast, re, collections
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.dirname(HERE), "out", "rl") + "/"; MODEL = "/path/to/scratch/models/Qwen2.5-7B-Instruct"
Q = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.dirname(HERE)), "toolbox", "out", "gq4", "gq4_candidates.jsonl"))]
def opts(q): o = q["options"]; return ast.literal_eval(o) if isinstance(o, str) else o
SYS = "You are an expert in epidemiology, clinical pharmacology and human genetics. Answer from your own knowledge; no data are available. Reply with ONLY the letter of the option you judge most likely."
def prompt(q): return [{"role": "system", "content": SYS}, {"role": "user", "content": q["question"] + "\n\nOptions:\n" + "\n".join(f"{'ABCDEFGH'[i]}. {o}" for i, o in enumerate(opts(q))) + "\n\nAnswer (one letter):"}]
gold = [opts(q).index(q["gold"]) for q in Q]; cat = [q["cat"] for q in Q]
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
def run(adapter):
    m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0})
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter)
    m.eval(); out = []
    for i in range(0, len(Q), 16):
        ps = [tok.apply_chat_template(prompt(q), tokenize=False, add_generation_prompt=True) for q in Q[i:i + 16]]; enc = tok(ps, return_tensors="pt", padding=True).to(0)
        with torch.no_grad(): o = m.generate(**enc, max_new_tokens=4, do_sample=False, pad_token_id=tok.pad_token_id)
        out += tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    del m; torch.cuda.empty_cache(); pred = []
    for x in out:
        g = re.search(r"[A-H]", x.upper()); pred.append("ABCDEFGH".index(g.group(0)) if g else -1)
    return pred
arms = [("base", "")] + [tuple(a.split("=", 1)) for a in sys.argv[1:]]; P = {n: run(a) for n, a in arms}; json.dump(dict(gold=gold, cat=cat, pred=P), open(OUT + "transfer_rweq4.json", "w"))
maj = collections.Counter(gold).most_common(1)[0]; print(f"questions {len(Q)} | gold distribution {dict(collections.Counter(gold))} | always answering the most common option: {100 * maj[1] / len(Q):.1f}%")
rng = np.random.default_rng(0); g = np.array(gold)
for n in P:
    p = np.array(P[n]); acc = (p == g); bs = [acc[rng.integers(0, len(g), len(g))].mean() for _ in range(2000)]
    print(f"{n:10s} accuracy {100 * acc.mean():.1f}% [{100 * np.percentile(bs, 2.5):.1f}, {100 * np.percentile(bs, 97.5):.1f}] | unparsed {int((p < 0).sum())} | answers {dict(collections.Counter(P[n]))} | by category " + " ".join(f"{c} {100 * acc[np.array(cat) == c].mean():.0f}%" for c in sorted(set(cat))))
    if n != "base":
        d = acc.astype(float) - (np.array(P["base"]) == g); bs = [d[rng.integers(0, len(g), len(g))].mean() for _ in range(4000)]; print(f"           minus base: {100 * d.mean():+.1f} points [{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}]")
