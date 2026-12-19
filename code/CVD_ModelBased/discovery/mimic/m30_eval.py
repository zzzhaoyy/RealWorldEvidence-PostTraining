#!/usr/bin/env python3
"""MIMIC-IV, step 6 — answers of a local model (base or base + LoRA) on the MIMIC questions, scored in both orders of the two named options (position-free), plus a recall probe of the evidence corpus.
Recall probe: 400 disease-course effects of TEST conditions; the model is given the third wording of the corpus up to the '=' sign and continues; the number it writes is compared with the number in the corpus.
Usage: CUDA_VISIBLE_DEVICES=0 python mimic/m30_eval.py --name base|<label> [--adapter DIR] [--splits seen,val,test,rev_val,rev_test]  ->  out/mimic/order_<name>__<split>.json, probe_<name>.json"""
import sys, os, json, argparse, re, math, random
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import menv as E
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--adapter", default=""); ap.add_argument("--splits", default="seen,val,test,rev_val,rev_test"); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--bs", type=int, default=64); ap.add_argument("--probe", type=int, default=1); a = ap.parse_args()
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
for split in a.splits.split(","):
    qs = E.questions(split)
    if not qs: continue
    sw = [dict(q, options=[q["options"][1], q["options"][0], q["options"][2]]) for q in qs]; s0 = scores(qs); s1 = scores(sw); g = np.array([q["gold"] for q in qs]); p0 = s0.argmax(1); p1 = np.array([1, 0, 2])[s1.argmax(1)]; free = (s0 + s1[:, [1, 0, 2]]).argmax(1)
    json.dump(dict(name=a.name, split=split, qids=[q["qid"] for q in qs], s_orig=s0.tolist(), s_swap=s1.tolist(), pred_orig=p0.tolist(), pred_swap=p1.tolist(), pred_free=free.tolist()), open(E.OUT + f"order_{a.name}__{split}.json", "w"))
    print(f"  {a.name:14s} {split:8s}: n={len(qs)} | original order {100 * (p0 == g).mean():.1f} | swapped {100 * (p1 == g).mean():.1f} | position-free {100 * (free == g).mean():.1f} | same option in both orders {100 * (p0 == p1).mean():.1f}% | answers {np.bincount(free, minlength=3).tolist()} truth {np.bincount(g, minlength=3).tolist()}", flush=True)
if a.probe:
    G = json.load(open(E.OUT + "grid.json")); SP = json.load(open(E.OUT + "split.json")); res = {}
    for s in ("train", "test"):
        cells = [(e, t, c["D"][0]) for e in G["CRS"] for t, c in G["CRS"][e].items() if len(c) == 3 and SP[e]["split"] == s and SP[t]["split"] == s]; random.Random(1).shuffle(cells); cells = cells[:400]
        ps = [f"Disease course (MIMIC-IV): {SP[e]['name']} at the first encounter versus no {SP[e]['name']}, rate ratio for a new diagnosis of {SP[t]['name']} at later encounters =" for e, t, _ in cells]; outs = []
        for i in range(0, len(ps), 64):
            enc = tok(ps[i:i + 64], return_tensors="pt", padding=True).to(0)
            with torch.no_grad(): o = m.generate(**enc, max_new_tokens=7, do_sample=False, pad_token_id=tok.pad_token_id)
            outs += tok.batch_decode(o[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        v = [(float(g.group(0)) if (g := re.search(r"\d+(\.\d+)?", x)) else None) for x in outs]; ok = [(math.log(p), l) for p, (_, _, l) in zip(v, cells) if p and 0.01 < p < 100]
        r = float(np.corrcoef([x for x, _ in ok], [y for _, y in ok])[0, 1]) if len(ok) > 20 and np.std([x for x, _ in ok]) > 0 else float("nan"); mae = float(np.mean([abs(x - y) for x, y in ok])) if ok else float("nan"); side = float(np.mean([(x > 0) == (y > 0) for x, y in ok])) if ok else float("nan")
        res[s] = dict(n=len(cells), parsed=len(ok), corr=r, mae_log=mae, same_side=side, share_above_1=float(np.mean([l > 0 for _, _, l in cells])), examples=outs[:5]); print(f"  {a.name:14s} recall probe, {s} conditions: parsed {len(ok)}/{len(cells)} | correlation of log ratio with the corpus {r:.3f} | mean abs error (log) {mae:.3f} | same side of 1: {100 * side:.1f}% (corpus: {100 * res[s]['share_above_1']:.1f}% above 1) | e.g. {outs[:3]}", flush=True)
    json.dump(res, open(E.OUT + f"probe_{a.name}.json", "w"))
