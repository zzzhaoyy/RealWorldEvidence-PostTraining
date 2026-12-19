#!/usr/bin/env python3
"""Hidden-state probe, step 1: extract (2026-12-03). For the 9,592 training questions of the main model (data/sft_joint.json, system + user turns only, no answer)
and the directional + 'none' test questions of the downstream suite (UKB / MIMIC, one- and two-entity forms), store the hidden state at the answer position
(the last prompt token after the chat template's generation prompt) in a few layers, once with the options as printed and once with the first two option lines
exchanged (the same exchange as d10_eval.py). Step 2 (p11_probe_fit.py) fits linear read-outs on the TRAINING questions and scores the unseen test entities.
Usage: CUDA_VISIBLE_DEVICES=<gpu> python p10_probe_extract.py --name base [--adapter DIR] [--suites a.json,b.json --sets s1,s2 --no-train]  ->  /path/to/scratch/probe_cache/<name>.npz"""
import json, os, ast, argparse, time
import numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)) + "/"; B = os.path.dirname(os.path.dirname(H + "x")) + "/"; OUTD = "/path/to/scratch/probe_cache/"
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--adapter", default="")
ap.add_argument("--layers", default="8,12,16,20,24,28"); ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--suites", default=""); ap.add_argument("--sets", default=""); ap.add_argument("--no-train", action="store_true"); a = ap.parse_args()   # far sets (2026-12-03): e.g. --suites suite.json,suite_fin.json --sets sub_test,fin_within,fin_cross --no-train
os.makedirs(OUTD, exist_ok=True); os.chmod(OUTD, 0o700); OUTF = OUTD + a.name + ".npz"
if os.path.exists(OUTF): print("exists", OUTF); raise SystemExit
LAY = [int(x) for x in a.layers.split(",")]
def msgs(m): return ast.literal_eval(m) if isinstance(m, str) else m
TR = [] if a.no_train else json.load(open(B + "data/sft_joint.json")); S = [x for f in (a.suites.split(",") if a.suites else ["suite.json"]) for x in json.load(open(f if f.startswith("/") else H + f))]
SETS = tuple(a.sets.split(",")) if a.sets else ("ukb_test_within", "ukb_test_cross", "mimic_test_within", "mimic_test_cross")
TE = [x for x in S if x["set"] in SETS]
items = [("train", r["id"], msgs(r["messages"])[:2]) for r in TR] + [("test", x["id"], x["messages"][:2]) for x in TE]
def swapped(m):
    u = m[1]["content"]; head, rest = u.split("\nA. ", 1); la, rest = rest.split("\nB. ", 1); lb, rest = rest.split("\nC. ", 1)
    return [m[0], {"role": "user", "content": head + "\nA. " + lb + "\nB. " + la + "\nC. " + rest}]
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"; mdl = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
if a.adapter:
    from peft import PeftModel
    mdl = PeftModel.from_pretrained(mdl, a.adapter)
mdl.eval()
def run(ms):
    ps = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in ms]; order = sorted(range(len(ps)), key=lambda i: len(ps[i]))
    out = np.zeros((len(ps), len(LAY), mdl.config.hidden_size), np.float16); i = 0; t0 = time.time()
    while i < len(order):
        ix = order[i:i + a.bs]; enc = tok([ps[j] for j in ix], return_tensors="pt", padding=True).to(0)
        with torch.inference_mode(): hs = mdl(**enc, output_hidden_states=True).hidden_states
        out[ix] = torch.stack([hs[l][:, -1].float() for l in LAY], 1).cpu().numpy().astype(np.float16); i += a.bs
        if (i // a.bs) % 100 == 0: print(f"{i}/{len(ps)} {time.time() - t0:.0f}s", flush=True)
    return out
h0 = run([m for _, _, m in items]); h1 = run([swapped(m) for _, _, m in items])
np.savez(OUTF, ids=np.array([i for _, i, _ in items]), part=np.array([p for p, _, _ in items]), layers=np.array(LAY), h_orig=h0, h_swap=h1); os.chmod(OUTF, 0o600)
print("saved", OUTF, h0.shape, flush=True)
