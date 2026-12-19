#!/usr/bin/env python3
"""Exploration experiment 2: let the model choose which questions to put to the data.
Every training question costs an analysis of the cohort, so 'what to ask next' is where exploration has a price and a pay-off. Budget: 1,800 questions (as in the diversity runs).
  seed     600 random training-entity questions (UK Biobank within + cross). A first model M0 is trained on them.
  select   M0 answers the remaining 12,338 pool questions WITHOUT seeing their answers; the next 1,200 questions are chosen in three ways
             act_unc    the questions M0 is least sure about (highest entropy of its position-free answer)   = explore what it does not know
             act_rand   at random                                                                             = no strategy
             act_easy   the questions M0 is most sure about                                                   = the opposite strategy (control)
           Each set is the 600 seed questions + its 1,200; all three are trained from the base model for the same 300 steps and tested on the unseen entities.
  report   table of the three models on the core downstream sets
No patient data. Usage: python x20_active.py seed | CUDA_VISIBLE_DEVICES=<gpu> python x20_active.py select --adapter DIR | python x20_active.py report"""
import json, os, sys, random, argparse, collections
import numpy as np
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; DS = B + "downstream/"; M7 = "/path/to/scratch/models/Qwen2.5-7B-Instruct"
sys.path.insert(0, D + "kgx"); import kgenv as K
ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--adapter", default=""); ap.add_argument("--bs", type=int, default=32); a = ap.parse_args()
def row(q, form): return dict(id=f"ukb|{form}|{q['qid']}", cohort="ukb", qid=q["qid"], family=q["fam"], form=form, gold=q["gold"], source_split="train", messages=K.prompt(q, "none") + [{"role": "assistant", "content": "ABC"[q["gold"]]}])
POOL = [row(q, "within") for q in K.questions("within", "train")] + [row(q, "cross") for q in K.questions("cross", "train")]
rnd = random.Random(20261201); order = list(range(len(POOL))); rnd.shuffle(order); SEED = order[:600]; REST = order[600:]
def save(name, idx): rows = [POOL[i] for i in idx]; random.Random(0).shuffle(rows); json.dump(rows, open(DS + f"train/{name}.json", "w")); return rows
def desc(idx): r = [POOL[i] for i in idx]; return f"n {len(r)} | forms {dict(collections.Counter(x['form'] for x in r))} | families {dict(collections.Counter(x['family'] for x in r))} | answers A/B/none {[sum(x['gold'] == k for x in r) for k in (0, 1, 2)]}"
if a.mode == "seed":
    save("act_seed", SEED); print("pool", len(POOL), "| seed:", desc(SEED))
elif a.mode == "select":
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(M7); tok.padding_side = "left"; m = AutoModelForCausalLM.from_pretrained(M7, dtype=torch.bfloat16, device_map={"": 0}); m = PeftModel.from_pretrained(m, a.adapter); m.eval()
    LET = [[tok.encode(x, add_special_tokens=False)[0] for x in (c, " " + c)] for c in "ABC"]
    def sc(msgs):
        ps = [tok.apply_chat_template(mm, tokenize=False, add_generation_prompt=True) for mm in msgs]; o = sorted(range(len(ps)), key=lambda i: len(ps[i])); out = np.zeros((len(ps), 3), np.float32)
        for i in range(0, len(o), a.bs):
            ix = o[i:i + a.bs]; enc = tok([ps[j] for j in ix], return_tensors="pt", padding=True).to(0)
            with torch.inference_mode(): lp = torch.log_softmax(m(**enc).logits[:, -1].float(), -1)
            out[ix] = torch.stack([lp[:, ids].max(1).values for ids in LET], 1).cpu().numpy()
        return out
    def swap(mm):
        u = mm[1]["content"]; head, rest = u.split("\nA. ", 1); la, rest = rest.split("\nB. ", 1); lb, rest = rest.split("\nC. ", 1); return [mm[0], {"role": "user", "content": head + "\nA. " + lb + "\nB. " + la + "\nC. " + rest}]
    msgs = [POOL[i]["messages"][:2] for i in REST]; s = sc(msgs) + sc([swap(x) for x in msgs])[:, [1, 0, 2]]; p = np.exp(s / 2 - (s / 2).max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    ent = -(p * np.log(p + 1e-12)).sum(1); gold = np.array([POOL[i]["gold"] for i in REST]); acc = (p.argmax(1) == gold)
    by = np.argsort(-ent); unc = [REST[i] for i in by[:1200]]; easy = [REST[i] for i in by[-1200:]]; rr = list(REST); random.Random(7).shuffle(rr); rand = rr[:1200]
    for name, idx in (("act_unc", unc), ("act_rand", rand), ("act_easy", easy)): save(name, SEED + idx); print(f"{name}: selected part -> {desc(idx)}")
    pos = {r: k for k, r in enumerate(REST)}
    info = dict(pool=len(POOL), seed=len(SEED), m0_accuracy_on_rest=float(acc.mean()), entropy_quantiles=[float(x) for x in np.quantile(ent, [.1, .5, .9])], m0_accuracy_on_selected={n: float(acc[[pos[i] for i in idx]].mean()) for n, idx in (("act_unc", unc), ("act_rand", rand), ("act_easy", easy))})
    json.dump(info, open(DS + "out/active_select.json", "w"), indent=1); print(json.dumps(info))
else:
    S = json.load(open(DS + "suite.json")); core = [x for x in S if x["core"]]; info = json.load(open(DS + "out/active_select.json")) if os.path.exists(DS + "out/active_select.json") else {}
    cols = [("UKB within", lambda x: x["set"] == "ukb_test_within"), ("UKB cross", lambda x: x["set"] == "ukb_test_cross"), ("subgroup", lambda x: x["set"] == "sub_test"), ("v4 (not train ent.)", lambda x: x["set"] in ("v4", "v4b") and x["meta"]["entity_status"] != "train"), ("MIMIC", lambda x: x["set"].startswith("mimic_test"))]
    print("M0 (600 seed questions) on the rest of the pool:", info); print(f"{'':30s}" + "".join(f"{n:>20s}" for n, _ in cols))
    for arm, lab in (("base", "untrained"), ("act_easy", "600 + 1,200 most sure"), ("act_rand", "600 + 1,200 random"), ("act_unc", "600 + 1,200 least sure"), ("div_F_WX", "1,800 random (other draw)")):
        f = DS + f"out/{arm}.json"
        if not os.path.exists(f): continue
        d = json.load(open(f)); P = dict(zip(d["ids"], d["pred"])); print(f"{lab:30s}" + "".join(f"{100 * np.mean([P[x['id']] == x['gold'] for x in core if f_(x)]):20.1f}" for _, f_ in cols))
