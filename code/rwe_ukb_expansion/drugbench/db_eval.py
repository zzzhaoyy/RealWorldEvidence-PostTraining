#!/usr/bin/env python3
"""Drug-discovery benchmark suite: answers of one model (base, or base + LoRA adapter) on a suite built by build_suite.py or build_open.py.
  letter items  one forward pass; the score of each label is read at the answer position (first token of the label, with and without a leading space).
  gen items     greedy generation of at most max_new tokens.
Every model gets the same neutral system prompt (SYS) and the benchmark's own question text. Inputs longer than --maxlen tokens are cut on the left
(the options and the answer instruction are at the end). Output is written every 200 items, so an interrupted run resumes.
Usage: python db_eval.py --name NAME [--model DIR] [--adapter DIR] [--suite FILE] [--only letter|gen] [--limit N]   ->  out/NAME.json"""
import json, os, sys, argparse, time, hashlib
import numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)) + "/"
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--adapter", default="")
ap.add_argument("--suite", default=H + "suite_drugbench.json"); ap.add_argument("--only", default=""); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--maxlen", type=int, default=7000)
ap.add_argument("--budget", type=int, default=48000, help="padded tokens per batch"); ap.add_argument("--device", default="cuda:0"); a = ap.parse_args()
SYS = "You are an expert in drug discovery, clinical pharmacology and clinical trials."
S = json.load(open(a.suite)); S = [x for x in S if not a.only or x["mode"] == a.only]
if a.limit: S = S[::max(1, len(S) // a.limit)][:a.limit]
sha = hashlib.sha256(json.dumps([[x["id"], x["user"], x["labels"]] for x in S]).encode()).hexdigest()[:16]
OUTF = H + f"out/{a.name}.json"; os.makedirs(H + "out", exist_ok=True); OUT = dict(name=a.name, model=a.model, adapter=a.adapter, suite=os.path.basename(a.suite), sha=sha, system=SYS, res={})
if os.path.exists(OUTF):
    o = json.load(open(OUTF))
    if o.get("sha") == sha and o.get("model") == a.model and o.get("adapter") == a.adapter: OUT = o
todo = [x for x in S if x["id"] not in OUT["res"]]; print(f"{a.name}: {len(S)} items, {len(S) - len(todo)} done, {len(todo)} to run", flush=True)
if not todo: raise SystemExit
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"; tok.truncation_side = "left"
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": a.device})
if a.adapter:
    from peft import PeftModel
    m = PeftModel.from_pretrained(m, a.adapter)
m.eval(); core = m.get_base_model() if a.adapter else m      # the LoRA layers sit inside the base modules, so the trunk below runs with the adapter
kw = {"enable_thinking": False} if "qwen3" in a.model.lower() else {}
def text(x): return tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": x["user"]}], tokenize=False, add_generation_prompt=True, **kw)
def first_ids(label): return sorted({tok.encode(v, add_special_tokens=False)[0] for v in (label, " " + label)})
T = {x["id"]: text(x) for x in todo}; L = {i: min(a.maxlen, len(tok(t, add_special_tokens=False).input_ids)) for i, t in T.items()}
def batches(items):
    items = sorted(items, key=lambda x: -L[x["id"]]); b = []
    for x in items:
        if b and (len(b) + 1) * L[b[0]["id"]] > a.budget: yield b; b = []
        b.append(x)
    if b: yield b
def save(): json.dump(OUT, open(OUTF + ".tmp", "w")); os.replace(OUTF + ".tmp", OUTF)
t0 = time.time(); n = 0
for mode in ("letter", "gen"):
    for b in batches([x for x in todo if x["mode"] == mode]):
        enc = tok([T[x["id"]] for x in b], return_tensors="pt", padding=True, truncation=True, max_length=a.maxlen, add_special_tokens=False).to(a.device)
        with torch.no_grad():
            if mode == "letter":
                lg = core.lm_head(core.model(input_ids=enc.input_ids, attention_mask=enc.attention_mask).last_hidden_state[:, -1, :]).float()   # head on the answer position only
                for x, row in zip(b, lg):
                    sc = [float(torch.logsumexp(row[first_ids(l)], 0)) for l in x["labels"]]; OUT["res"][x["id"]] = dict(s=[round(v, 4) for v in sc], pred=int(np.argmax(sc)))
            else:
                g = m.generate(**enc, max_new_tokens=max(x["max_new"] for x in b), do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
                for x, row in zip(b, g): OUT["res"][x["id"]] = dict(text=tok.decode(row[enc.input_ids.shape[1]:], skip_special_tokens=True))
        n += len(b)
        if n % 200 < len(b): save(); print(f"  {mode} {n}/{len(todo)}  {time.time() - t0:.0f}s  longest {L[b[0]['id']]} tok", flush=True)
save(); print(f"{a.name}: done, {len(OUT['res'])} answers, {time.time() - t0:.0f}s", flush=True)
