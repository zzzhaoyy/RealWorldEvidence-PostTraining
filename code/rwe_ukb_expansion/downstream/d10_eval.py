#!/usr/bin/env python3
"""Downstream suite: answers of one model (base, or base + LoRA adapter) on suite.json. The score of each option letter is read at the answer position.
Items with swap=True are scored in both orders of the first two options and the scores of the same option are added (position-free answer).
Usage: CUDA_VISIBLE_DEVICES=<gpu> python d10_eval.py --name NAME [--model DIR] [--adapter DIR] [--core] [--sets a,b]  ->  downstream/out/NAME.json"""
import json, os, sys, argparse, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--adapter", default="")
ap.add_argument("--core", action="store_true"); ap.add_argument("--sets", default=""); ap.add_argument("--bs", type=int, default=48); ap.add_argument("--suite", default=HERE + "suite.json"); a = ap.parse_args()
S = json.load(open(a.suite)); S = [x for x in S if (not a.core or x["core"]) and (not a.sets or x["set"] in a.sets.split(","))]; os.makedirs(HERE + "out", exist_ok=True); OUTF = HERE + f"out/{a.name}.json"
import evalguard as EG      # 2026-12-12 (audit T6): an existing output is reused only when it was made with the same model, adapter and questions
MAN = EG.manifest(a.name, a.model, a.adapter, EG.sha_obj([[x["id"], x["messages"], x["gold"], x["swap"]] for x in S]), os.path.abspath(__file__), core=a.core, sets=a.sets)
if EG.reuse(OUTF, MAN): raise SystemExit
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"; m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
if a.adapter:
    from peft import PeftModel
    m = PeftModel.from_pretrained(m, a.adapter)
m.eval(); LET = "ABCDEFGHIJ"; IDS = [[tok.encode(x, add_special_tokens=False)[0] for x in (c, " " + c)] for c in LET]
def swapped(x):
    """the same item with the first two option lines exchanged (the letters stay in place)"""
    u = x["messages"][1]["content"]; head, rest = u.split("\nA. ", 1); la, rest = rest.split("\nB. ", 1); lb, rest = rest.split("\nC. ", 1)
    return [x["messages"][0], {"role": "user", "content": head + "\nA. " + lb + "\nB. " + la + "\nC. " + rest}]
def scores(msgs):
    ps = [tok.apply_chat_template(mm, tokenize=False, add_generation_prompt=True, enable_thinking=False) for mm in msgs]; order = sorted(range(len(ps)), key=lambda i: len(ps[i])); out = np.zeros((len(ps), len(LET)), np.float32); i = 0
    while i < len(order):
        bs = a.bs if len(ps[order[i]]) < 3000 else max(4, a.bs // 6); ix = order[i:i + bs]; enc = tok([ps[j] for j in ix], return_tensors="pt", padding=True).to(0)
        with torch.inference_mode(): lp = torch.log_softmax(m(**enc).logits[:, -1].float(), -1)
        out[ix] = torch.stack([lp[:, ids].max(1).values for ids in IDS], 1).cpu().numpy(); i += bs
    return out
t0 = time.time(); s0 = scores([x["messages"] for x in S]); sw = [i for i, x in enumerate(S) if x["swap"]]; s1 = scores([swapped(S[i]) for i in sw]); pred = [None] * len(S); pred_orig = [int(s0[i, :x['n_opt']].argmax()) for i, x in enumerate(S)]
pos = {i: k for k, i in enumerate(sw)}
for i, x in enumerate(S):
    n = x["n_opt"]; v = s0[i, :n].copy()
    if x["swap"]: v = v + s1[pos[i]][[1, 0, 2]]
    pred[i] = int(v.argmax())
EG.write(OUTF, dict(name=a.name, model=a.model, adapter=a.adapter, core=a.core, ids=[x["id"] for x in S], pred=pred, pred_orig=pred_orig, s0=[[round(float(v), 3) for v in s0[i, :x["n_opt"]]] for i, x in enumerate(S)],
               s1={x["id"]: [round(float(v), 3) for v in s1[pos[i]][[1, 0, 2]]] for i, x in enumerate(S) if x["swap"]}), MAN)   # s1 (2026-12-03): swapped-order scores mapped back to the printed positions
acc = {}
for x, p in zip(S, pred): acc.setdefault(x["set"], []).append(p == x["gold"])
print(f"{a.name}: {len(S)} items in {time.time() - t0:.0f}s | " + " | ".join(f"{k} {100 * np.mean(v):.1f}" for k, v in acc.items()), flush=True)
