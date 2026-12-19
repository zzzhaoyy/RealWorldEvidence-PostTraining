#!/usr/bin/env python3
"""CPT injection, storage test (2026-12-03): was the injected region-D number STORED, independent of whether the model can use it to answer questions?
For every region-D effect of an IN test entity (written into the injection text) and of an OUT test entity (never in any text), the fact sentence of
c10_build_inject.py is cut just before its number (wordings 0 and 2). The model sees the prefix as plain text (no chat template, as in the injection rows) and
is scored on two continuations: the true number and the number of another effect of the SAME family (a random fact of another entity whose log effect differs
by at least 0.2, seed 0), formatted the same way. Score = share of facts where the true number has the higher summed log-probability (chance 50).
A model that stored the IN facts is far above 50 on IN and not on OUT; the untrained model and F3 (QA only) give the baseline for 'guessable from the names'.
Aggregates only (region-D effect estimates).
Usage: CUDA_VISIBLE_DEVICES=<gpu> python c12_storage_test.py --name NAME [--adapter DIR]  ->  out/storage_<NAME>.json"""
import json, os, re, math, random, argparse, collections
import numpy as np, torch
H = os.path.dirname(os.path.abspath(__file__)) + "/"; W = H + "../cpt_focus_v1/why_cpt/"
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--adapter", default="")
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--distractor", choices=["family", "target", "near"], default="family"); a = ap.parse_args()
# --distractor target (2026-12-03, v2): the other number comes from ANOTHER ENTITY on the SAME family AND target, so typical values of the target (learnable from
# training-entity facts) cannot separate the two; v1 (family) was beaten by OUT entities too (inj_mixP IN 89.9 / OUT 90.0); v2 (target) as well (85.3 / 85.1).
# --distractor near (v3): the other number is the SAME effect moved a little (log ratio +-0.15; SD scales +-max(30%, 0.03)), random sign (seed 0): only a model that
# stored the exact number separates them; calibration of general knowledge to UK Biobank scales does not.
src = open(W + "c10_build_inject.py").read(); NS = {"__file__": W + "c10_build_inject.py"}; exec(src.split("# ---- P: profiles")[0], NS)   # CELL, IN, OUT, fact(): definitions only, writes nothing
CELL, IN, OUT, fact = NS["CELL"], NS["IN"], NS["OUT"], NS["fact"]
rng = random.Random(0); byfam = collections.defaultdict(list)
for k in CELL: byfam[k[1]].append(k)
NUM = re.compile(r"[+-]?\d+\.\d+")
items = []
for (p, f, t), c in sorted(CELL.items()):
    grp = "IN" if p in IN else "OUT" if p in OUT else None
    if grp is None: continue
    if a.distractor == "near":
        dd = 0.15 if f in ("C2D", "B2C", "G2C", "G2D") else max(0.3 * abs(c["d"]), 0.03); alt = c["d"] + (dd if rng.random() < 0.5 else -dd)
    else:
        others = [k for k in byfam[f] if k[0] != p and abs(CELL[k]["d"] - c["d"]) >= 0.2 and (a.distractor == "family" or k[2] == t)]
        if not others: continue
        alt = CELL[rng.choice(others)]["d"]
    for k in (0, 2):
        s_true, s_alt = fact(p, f, t, c["d"], k), fact(p, f, t, alt, k)
        mt, ma = list(NUM.finditer(s_true)), list(NUM.finditer(s_alt))
        if not mt or not ma: continue
        mt, ma = mt[-1], ma[-1]                      # the effect is the last number of the sentence (variant names carry none)
        if s_true[:mt.start()] != s_alt[:ma.start()] or mt.group() == ma.group(): continue
        items.append(dict(grp=grp, fam=f, ent=p, k=k, prefix=s_true[:mt.start()], cand=[mt.group(), ma.group()]))
print(len(items), "items", collections.Counter(x["grp"] for x in items), flush=True)
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "right"
mdl = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
if a.adapter:
    from peft import PeftModel
    mdl = PeftModel.from_pretrained(mdl, a.adapter)
mdl.eval()
def score(pairs):
    out = []
    for i in range(0, len(pairs), a.bs):
        B = pairs[i:i + a.bs]; P = [tok(p, add_special_tokens=False)["input_ids"] for p, _ in B]; C = [tok(p + c, add_special_tokens=False)["input_ids"] for p, c in B]
        L = max(len(c) for c in C); ids = torch.full((len(B), L), tok.pad_token_id); att = torch.zeros((len(B), L), dtype=torch.long)
        for j, c in enumerate(C): ids[j, :len(c)] = torch.tensor(c); att[j, :len(c)] = 1
        with torch.inference_mode():
            lg = mdl(input_ids=ids.to(0), attention_mask=att.to(0)).logits     # bf16; only the few positions of the number are turned into log-probabilities (memory, 2026-12-03)
            for j, (p, c) in enumerate(zip(P, C)):
                n0 = max(len(p) if c[:len(p)] == p else len(p) - 1, 1)   # the number may merge with the token before it; then score from the last shared token on
                lp = torch.log_softmax(lg[j, n0 - 1:len(c) - 1].float(), -1); out.append(float(lp[torch.arange(len(c) - n0), torch.tensor(c[n0:], device=lp.device)].sum()))
            del lg
    return out
s = score([(x["prefix"], x["cand"][0]) for x in items] + [(x["prefix"], x["cand"][1]) for x in items]); n = len(items)
for x, st, sa in zip(items, s[:n], s[n:]): x["right"] = st > sa; x["margin"] = st - sa
R = {}
for g in ("IN", "OUT"):
    xs = [x for x in items if x["grp"] == g]; R[g] = dict(n=len(xs), acc=100 * np.mean([x["right"] for x in xs]), margin=float(np.mean([x["margin"] for x in xs])),
                                                   by_family={f: 100 * np.mean([x["right"] for x in xs if x["fam"] == f]) for f in sorted({x["fam"] for x in xs})})
print(a.name, json.dumps(R), flush=True)
json.dump(dict(name=a.name, adapter=a.adapter, result=R, entity_acc={e: [int(sum(x["right"] for x in items if x["ent"] == e)), sum(1 for x in items if x["ent"] == e)] for e in sorted({x["ent"] for x in items})}),
          open(H + f"out/storage{dict(family='', target='2', near='3')[a.distractor]}_{a.name}.json", "w"), indent=1)
