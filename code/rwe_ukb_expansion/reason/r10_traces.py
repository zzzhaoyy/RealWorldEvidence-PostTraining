#!/usr/bin/env python3
"""Reason-then-answer, step 1: reasoning passages for the SFT questions, written by the UNTRAINED model itself (no teacher model).
For every question of data/sft_joint.json (training entities of both cohorts) the base model writes K passages at temperature 0.8 under the reason-then-answer prompt;
a passage is kept when its final answer equals the verified answer and it has at least MIN_WORDS words of reasoning. One kept passage per question becomes the SFT target.
(This is the usual warm start before RL in the literature: SFT on model-generated trajectories whose outcome is right. The passages are rationales selected by outcome, not verified reasoning.)
Usage: CUDA_VISIBLE_DEVICES=<gpu> python r10_traces.py [--k 3] [--bs 160]  ->  reason/traces_sft.json, reason/traces_stats.json, reason/traces_raw.jsonl"""
import json, os, sys, time, argparse, random, collections
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import rcommon as R
ap = argparse.ArgumentParser(); ap.add_argument("--k", type=int, default=3); ap.add_argument("--bs", type=int, default=160); ap.add_argument("--max_new", type=int, default=200); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
rows = json.load(open(R.B + "data/sft_joint.json"))
if a.limit: random.Random(20261201).shuffle(rows); rows = rows[:a.limit]          # a random subset (both cohorts, both forms)
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(R.M7); tok.padding_side = "left"; m = AutoModelForCausalLM.from_pretrained(R.M7, dtype=torch.bfloat16, device_map={"": 0}); m.eval()
prompts = [tok.apply_chat_template(R.to_reason(r["messages"]), tokenize=False, add_generation_prompt=True) for r in rows]; order = sorted(range(len(rows)), key=lambda i: len(prompts[i])); gen = [[] for _ in rows]; t0 = time.time(); raw = open(R.HERE + "traces_raw.jsonl", "w")
per = max(1, a.bs // a.k)
for s in range(0, len(order), per):
    ix = order[s:s + per]; enc = tok([prompts[i] for i in ix], return_tensors="pt", padding=True).to(0)
    with torch.inference_mode(): out = m.generate(**enc, do_sample=True, temperature=0.8, top_p=0.95, max_new_tokens=a.max_new, num_return_sequences=a.k, pad_token_id=tok.pad_token_id)
    txt = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    for j, i in enumerate(ix):
        gen[i] = [t.strip() for t in txt[j * a.k:(j + 1) * a.k]]; raw.write(json.dumps(dict(id=rows[i]["id"], gold=rows[i]["gold"], texts=gen[i])) + "\n")
    if (s // per) % 10 == 0: print(f"{s + len(ix)}/{len(rows)} questions, {time.time() - t0:.0f}s", flush=True)
raw.close(); kept = []; st = collections.defaultdict(list); rnd = random.Random(0)
for r, g in zip(rows, gen):
    par = [R.parse(t) for t in g]; ok = [p == r["gold"] and n >= R.MIN_WORDS for p, n in par]; key = (r["cohort"], r["form"], "none" if r["gold"] == 2 else "direction")
    st[key].append((np.mean([p == r["gold"] for p, _ in par]), any(ok), np.mean([p is not None for p, _ in par]), np.mean([p == 2 for p, _ in par])))
    if any(ok):
        t = g[rnd.choice([i for i, o in enumerate(ok) if o])]
        kept.append(dict(id=r["id"], cohort=r["cohort"], form=r["form"], family=r["family"], gold=r["gold"], source_split="train", messages=R.to_reason(r["messages"]) + [{"role": "assistant", "content": t}]))
json.dump(kept, open(R.HERE + "traces_sft.json", "w"))
S = {" | ".join(k): dict(n=len(v), sample_accuracy=100 * float(np.mean([x[0] for x in v])), question_with_a_kept_passage=100 * float(np.mean([x[1] for x in v])), has_answer_line=100 * float(np.mean([x[2] for x in v])), says_none=100 * float(np.mean([x[3] for x in v]))) for k, v in sorted(st.items())}
allv = [x for v in st.values() for x in v]; S["ALL"] = dict(n=len(allv), sample_accuracy=100 * float(np.mean([x[0] for x in allv])), question_with_a_kept_passage=100 * float(np.mean([x[1] for x in allv])), has_answer_line=100 * float(np.mean([x[2] for x in allv])), says_none=100 * float(np.mean([x[3] for x in allv])), kept=len(kept), words_median=float(np.median([len(k["messages"][-1]["content"].split()) for k in kept])) if kept else 0.0)
json.dump(S, open(R.HERE + "traces_stats.json", "w"), indent=1); print(json.dumps(S, indent=1)); print("example:\n", kept[0]["messages"][1]["content"][-400:], "\n--->\n", kept[0]["messages"][-1]["content"]) if kept else None
