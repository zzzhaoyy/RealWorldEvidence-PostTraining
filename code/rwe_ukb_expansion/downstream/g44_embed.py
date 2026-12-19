#!/usr/bin/env python3
"""Hidden-state representation of every entity name, as the questions print it (2026-12-14, development analysis for the question
'which link lets the model carry answers over to an unseen disease'). No cohort data enter: the input is the entity names only.
For every entity (168) the name is put in a neutral carrier ('the condition X' / 'the drug class X' / 'the genetic variant X') and the hidden state
at the last token of the name is stored for layers 0, 4, ..., last. With --adapter the same is done for a trained model.
Usage: python g44_embed.py --name base            -> out/g_embed_base.npz
       python g44_embed.py --name full_s2 --adapter runs/gr_FULL_s2/adapter"""
import json, os, re, argparse, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
H = os.path.dirname(os.path.abspath(__file__)) + "/"
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--adapter", default=None)
ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); a = ap.parse_args()
OUT = H + f"out/g_embed_{a.name}.npz"; assert not os.path.exists(OUT), OUT
T2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json"))
# the string the questions print for an entity: harvested from the option lines of the two-entity questions, else the raw entity name
disp = {p: v["entity"] for p, v in T2.items()}
for f in ("suite_gpool.json", "suite_gtest.json", "suite_gconf.json"):
    for x in json.load(open(H + f)):
        m = x["meta"]
        if not m["type"].startswith("col|"): continue
        opts = re.findall(r"^[AB]\. (.+)$", x["messages"][-1]["content"], flags=re.M); tk = x["id"].split("|")
        for p in [t for t in tk if t in T2][-2:]:
            hit = [o for o in opts if o == T2[p]["entity"] or o.startswith(T2[p]["entity"] + " ")]
            if hit: disp[p] = hit[0]
CAR = {"cond": "the condition ", "drug": "the drug class ", "gene": "the genetic variant "}
ids = sorted(T2); texts = [CAR[T2[p]["kind"]] + disp[p] for p in ids]
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
if a.adapter:
    from peft import PeftModel
    m = PeftModel.from_pretrained(m, H + a.adapter if not a.adapter.startswith("/") else a.adapter)
m.eval(); E = []
with torch.no_grad():
    for i in range(0, len(texts), 24):
        b = tok(texts[i:i + 24], return_tensors="pt", padding=True).to(m.device)
        hs = m(**b, output_hidden_states=True).hidden_states
        L = list(range(0, len(hs), 4)); L = L if L[-1] == len(hs) - 1 else L + [len(hs) - 1]
        E.append(torch.stack([hs[l][:, -1, :].float() for l in L], 1).cpu().numpy())
E = np.concatenate(E, 0); np.savez_compressed(OUT, ids=np.array(ids), texts=np.array(texts), layers=np.array(L), emb=E.astype(np.float32))
print("saved", OUT, E.shape, "layers", L, "| examples:", texts[0], "|", texts[-1], "|", [t for t in texts if "variant" in t][:2])
