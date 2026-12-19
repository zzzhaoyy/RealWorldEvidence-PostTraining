#!/usr/bin/env python3
"""MATCH experiment, evaluation by generation on the TEST conditions (unseen everywhere), all sizes: 2-6 candidates x 1-4 findings. Greedy check-then-answer replies.
Reported: answer accuracy (chance = 1 / candidates) overall, for the SMALL sizes the models were trained on (<= 3 candidates and <= 2 findings) and the LARGE ones;
share of table cells that agree with the cohort; how often the answer follows from the model's own table; accuracy when its table singles out exactly one option and when
it does not (no option or several options satisfy every finding - the case no gold table ever shows).
Usage: CUDA_VISIBLE_DEVICES=<gpu> python k50_eval.py --name NAME [--model DIR] [--adapter DIR] [--limit N]  ->  compose/out/NAME.json"""
import json, os, sys, time, argparse, random
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import kcommon as KC
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--model", default=KC.M7); ap.add_argument("--adapter", default=""); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--max_new", type=int, default=260); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--set", default="match_test"); a = ap.parse_args()
os.makedirs(KC.HERE + "out", exist_ok=True); OUTF = KC.HERE + f"out/{a.name}.json"
if os.path.exists(OUTF): print("exists:", OUTF); raise SystemExit
S = [x for x in json.load(open(KC.HERE + "match_suite.json")) if x["set"] == a.set]
if a.limit: random.Random(0).shuffle(S); S = S[:a.limit]
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"; m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
if a.adapter:
    from peft import PeftModel
    m = PeftModel.from_pretrained(m, a.adapter)
m.eval(); ps = [tok.apply_chat_template(KC.to_check(x["messages"]), tokenize=False, add_generation_prompt=True, enable_thinking=False) for x in S]; order = sorted(range(len(ps)), key=lambda i: len(ps[i])); text = [None] * len(ps); t0 = time.time()
for s in range(0, len(order), a.bs):
    ix = order[s:s + a.bs]; enc = tok([ps[i] for i in ix], return_tensors="pt", padding=True).to(0)
    with torch.inference_mode(): out = m.generate(**enc, do_sample=False, max_new_tokens=a.max_new, pad_token_id=tok.pad_token_id)
    for i, t in zip(ix, tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)): text[i] = t.strip()
sc = [KC.scores(t, x["meta"], x["gold"]) for t, x in zip(text, S)]; single = []
for t, x in zip(text, S): _, tb = KC.parse(t, x["meta"]["m"], x["meta"]["c"]); single.append(sum(all(v == 1 for v in r) for r in tb) == 1)
json.dump(dict(name=a.name, model=a.model, adapter=a.adapter, ids=[x["id"] for x in S], text=text, scores=sc, single=single), open(OUTF, "w"))
ans = np.array([s["answer"] or 0 for s in sc], float); small = np.array([x["meta"]["m"] <= 3 and x["meta"]["c"] <= 2 for x in S]); sg = np.array(single); M = np.array([x["meta"]["m"] for x in S]); Cn = np.array([x["meta"]["c"] for x in S])
cells = [s["cells"] for s in sc if s["cells"] is not None]; cons = [s["consistent"] for s in sc if s["consistent"] is not None]
print(f"{a.name}: {len(S)} questions in {time.time() - t0:.0f}s | answer line {100 * np.mean([s['answer'] is not None for s in sc]):.1f}% | table stated {100 * np.mean([s['stated'] for s in sc]):.1f}%")
print(f"  answer right: all {100 * ans.mean():.1f} (chance {100 * np.mean(1 / M):.1f}) | small sizes {100 * ans[small].mean():.1f} (n {int(small.sum())}) | large sizes {100 * ans[~small].mean():.1f} (n {int((~small).sum())})")
print("  by candidates: " + "  ".join(f"{k}: {100 * ans[M == k].mean():.1f}" for k in (2, 3, 4, 6)) + " | by findings: " + "  ".join(f"{k}: {100 * ans[Cn == k].mean():.1f}" for k in (1, 2, 3, 4)))
print(f"  table cells that agree with the cohort {100 * np.mean(cells):.1f}% | answer follows from its own table {100 * np.mean(cons):.1f}% | its table singles out one option in {100 * sg.mean():.1f}% of questions: then right {100 * ans[sg].mean():.1f}; otherwise right {100 * ans[~sg].mean():.1f} (chance {100 * np.mean(1 / M[~sg]):.1f})")
