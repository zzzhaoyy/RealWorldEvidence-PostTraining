#!/usr/bin/env python3
"""Second set of unseen entities for the comparisons answered from two numbers: the VALIDATION entities (never used to train any number model).
Same procedure as the derived comparisons of g40_eval.py, on K.questions(form, 'val'): the model is asked the number of each of the two cells, the larger absolute value wins.
Usage: CUDA_VISIBLE_DEVICES=<gpu> python g41_derived_val.py --name NAME [--model DIR] [--adapter DIR]  ->  graded/out_val/NAME.json"""
import json, os, sys, time, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gcommon as C
sys.path.insert(0, "/path/to/workspace/CVD_ModelBased/discovery/kgx"); import kgenv as K
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--model", default=C.M7); ap.add_argument("--adapter", default=""); ap.add_argument("--bs", type=int, default=128); a = ap.parse_args()
os.makedirs(C.HERE + "out_val", exist_ok=True); OUTF = C.HERE + f"out_val/{a.name}.json"
SCALE = {"C2D": "ratio", "B2C": "ratio", "C2B": "sd", "R2B": "sd"}; TYP = json.load(open(C.HERE + "typical.json")); typical = lambda f, t: TYP["target"].get(f"{f}|{t}", TYP["family"][f]); CMP = []; need = {}
for form in ("within", "cross"):
    for q in K.questions(form, "val"):
        if q["fam"] not in SCALE or q["gold"] == 2: continue
        ca, cb = ((q["pid"], q["fam"], q["a"]), (q["pid"], q["fam"], q["b"])) if form == "within" else ((q["pid"], q["fam"], q["target"]), (q["pid_b"], q["fam"], q["target"]))
        CMP.append(dict(qid=q["qid"], form=form, fam=q["fam"], a="|".join(ca), b="|".join(cb), gold=q["gold"], cluster=q["cluster"], cluster_b=q.get("cluster_b"))); need["|".join(ca)] = ca; need["|".join(cb)] = cb
items = [(k, [{"role": "system", "content": C.SYS}, {"role": "user", "content": C.NUMQ[fam](K.T2[pid]["entity"], t)}]) for k, (pid, fam, t) in need.items()]
sys.path.insert(0, os.path.normpath(C.HERE + "../downstream")); import evalguard as EG      # 2026-12-12 (audit T6): reuse an existing output only when it was made with the same model, adapter and questions
MAN = EG.manifest(a.name, a.model, a.adapter, EG.sha_obj([items, [[c["qid"], c["gold"]] for c in CMP]]), os.path.abspath(__file__))
if EG.reuse(OUTF, MAN): raise SystemExit
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"; m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
if a.adapter:
    from peft import PeftModel
    m = PeftModel.from_pretrained(m, a.adapter)
m.eval(); ps = [tok.apply_chat_template(mm, tokenize=False, add_generation_prompt=True, enable_thinking=False) for _, mm in items]; order = sorted(range(len(ps)), key=lambda i: len(ps[i])); rep = [None] * len(ps); t0 = time.time()
for s in range(0, len(order), a.bs):
    ix = order[s:s + a.bs]; enc = tok([ps[i] for i in ix], return_tensors="pt", padding=True).to(0)
    with torch.inference_mode(): out = m.generate(**enc, do_sample=False, max_new_tokens=12, pad_token_id=tok.pad_token_id)
    for i, t in zip(ix, tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)): rep[i] = t.strip()
REP = {k: r for (k, _), r in zip(items, rep)}; D = []
def mag(key, fam): p = C.parse_num(REP.get(key, ""), SCALE[fam]); return None if p is None else abs(p)
for c in CMP:
    pa, pb = mag(c["a"], c["fam"]), mag(c["b"], c["fam"]); ta, tb = (abs(typical(c["fam"], k.split("|")[2])) for k in (c["a"], c["b"]))
    D.append(dict(c, ok=0.5 if pa is None or pb is None or pa == pb else float((0 if pa > pb else 1) == c["gold"]), typical_ok=0.5 if ta == tb else float((0 if ta > tb else 1) == c["gold"])))
EG.write(OUTF, dict(name=a.name, replies=REP, derived=D), MAN)
print(f"{a.name}: {len(items)} cells in {time.time() - t0:.0f}s | " + " | ".join(f"{f} n {sum(d['form'] == f for d in D)}: {100 * np.mean([d['ok'] for d in D if d['form'] == f]):.1f} (typical values {100 * np.mean([d['typical_ok'] for d in D if d['form'] == f]):.1f})" for f in ("within", "cross")), flush=True)
