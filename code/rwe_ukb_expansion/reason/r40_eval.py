#!/usr/bin/env python3
"""Reason-then-answer, evaluation by generation. The model writes its passage greedily under the reason-then-answer prompt; the answer is read from the last 'Answer: X' line.
In addition the scores of the three letters are read at the answer position (one more forward pass on prompt + passage + 'Answer:'), which gives the forced choice between the two
named options and makes the numbers comparable with the letter-only models (d23_direction.py).
Sets: the core UK Biobank and MIMIC test questions (unseen entities), the UK Biobank reversal pairs, the single-effect test questions. Both orders of the first two options are run
when --swap is given (answers then: sum of the letter scores over the two orders).
Usage: CUDA_VISIBLE_DEVICES=<gpu> python r40_eval.py --name NAME [--model DIR] [--adapter DIR] [--limit N] [--swap]  ->  reason/out/NAME.json"""
import json, os, sys, time, argparse, random
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import rcommon as R
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--model", default=R.M7); ap.add_argument("--adapter", default=""); ap.add_argument("--bs", type=int, default=96); ap.add_argument("--max_new", type=int, default=220)
ap.add_argument("--limit", type=int, default=0, help="random subset per set (0 = all)"); ap.add_argument("--swap", action="store_true"); ap.add_argument("--sets", default="ukb_test_within,ukb_test_cross,mimic_test_within,mimic_test_cross,eff_test"); a = ap.parse_args()
os.makedirs(R.HERE + "out", exist_ok=True); OUTF = R.HERE + f"out/{a.name}.json"
if os.path.exists(OUTF): print("exists:", OUTF); raise SystemExit
S = [x for x in json.load(open(R.B + "downstream/suite.json")) if x["core"]] + json.load(open(R.B + "downstream/suite_eff.json")); want = a.sets.split(","); sel = []
for s in want:
    q = [x for x in S if x["set"] == s]
    if a.limit and len(q) > a.limit: random.Random(0).shuffle(q); q = q[:a.limit]
    sel += q
S = sel
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"; m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
if a.adapter:
    from peft import PeftModel
    m = PeftModel.from_pretrained(m, a.adapter)
m.eval(); IDS = [[tok.encode(x, add_special_tokens=False)[0] for x in (c, " " + c)] for c in "ABC"]
def run(msgs):
    """greedy passages, parsed answers and letter scores at the answer position"""
    ps = [tok.apply_chat_template(R.to_reason(mm), tokenize=False, add_generation_prompt=True, enable_thinking=False) for mm in msgs]; order = sorted(range(len(ps)), key=lambda i: len(ps[i])); text = [None] * len(ps); sc = np.full((len(ps), 3), -30.0, np.float32)
    for s in range(0, len(order), a.bs):
        ix = order[s:s + a.bs]; enc = tok([ps[i] for i in ix], return_tensors="pt", padding=True).to(0)
        with torch.inference_mode(): out = m.generate(**enc, do_sample=False, max_new_tokens=a.max_new, pad_token_id=tok.pad_token_id)
        tx = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True); ctx = []
        for i, t in zip(ix, tx):
            text[i] = t.strip(); mm_ = list(R.ANS.finditer(t)); ctx.append(ps[i] + (t[:mm_[-1].start()] if mm_ else t.rstrip() + "\n") + "Answer:")
        enc2 = tok(ctx, return_tensors="pt", padding=True).to(0)
        with torch.inference_mode(): lp = torch.log_softmax(m(**enc2).logits[:, -1].float(), -1)
        sc[ix] = torch.stack([lp[:, ids].max(1).values for ids in IDS], 1).cpu().numpy()
        if (s // a.bs) % 10 == 0: print(f"  {s + len(ix)}/{len(ps)} {time.time() - t0:.0f}s", flush=True)
    return text, sc
t0 = time.time(); text, s0 = run([x["messages"] for x in S]); parsed = [R.parse(t) for t in text]; score = s0.copy()
if a.swap: _, s1 = run([R.swap_user(x["messages"]) for x in S]); score = s0 + s1[:, [1, 0, 2]]
json.dump(dict(name=a.name, model=a.model, adapter=a.adapter, swap=a.swap, ids=[x["id"] for x in S], pred_text=[p for p, _ in parsed], words=[n for _, n in parsed], pred=[int(v.argmax()) for v in score], s0=[[round(float(v), 3) for v in r] for r in s0],
               score=[[round(float(v), 3) for v in r] for r in score], samples=[dict(id=S[i]["id"], gold=S[i]["gold"], text=text[i]) for i in range(0, len(S), max(1, len(S) // 60))]), open(OUTF, "w"))
print(f"{a.name}: {len(S)} items in {time.time() - t0:.0f}s | answer line present {100 * np.mean([p is not None for p, _ in parsed]):.1f}% | median words of reasoning {np.median([n for _, n in parsed]):.0f}")
for s in want:
    ix = [i for i, x in enumerate(S) if x["set"] == s]
    if not ix: continue
    g = np.array([S[i]["gold"] for i in ix]); pt = np.array([-1 if parsed[i][0] is None else parsed[i][0] for i in ix]); ps_ = score[ix].argmax(1); d = g != 2; fc = score[ix][:, :2].argmax(1)
    print(f"  {s:20s} n {len(ix):5d} | written answer right {100 * (pt == g).mean():5.1f} | letter scores: three options {100 * (ps_ == g).mean():5.1f}, forced choice on directional truths {100 * (fc[d] == g[d]).mean():5.1f} (n {int(d.sum())}) | says none {100 * (ps_ == 2).mean():5.1f} (truth {100 * (g == 2).mean():.1f})")
