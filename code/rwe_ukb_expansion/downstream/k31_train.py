#!/usr/bin/env python3
"""LoRA fine-tuning on question rows with either training target of k20_peg_core.py (hard | evidence). Same recipe as why_cpt/train_ablation.py: rank 32, alpha 64, dropout
0.05, seven projection modules, AdamW without weight decay, peak learning rate 1e-4, 20 warm-up steps then cosine decay, gradient norm 1, batch 32, bfloat16.
Only the answer letter is scored, at the position where the model starts its reply.
Usage: python k31_train.py --data rows.json --out DIR --loss hard|evidence --steps N --seed S [--model DIR] [--cpu]"""
import argparse, json, math, os, random, time, hashlib
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--loss", choices=["hard", "evidence"], required=True)
ap.add_argument("--steps", type=int, required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--cpu", action="store_true"); a = ap.parse_args()
ST = os.path.join(a.out, "status.json"); CFG = dict(data_sha256=hashlib.sha256(open(a.data, "rb").read()).hexdigest(), script_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(), loss=a.loss, steps=a.steps, seed=a.seed, bs=a.bs, lr=a.lr, model=a.model)
if os.path.exists(ST):
    o = json.load(open(ST))
    if o.get("status") == "complete" and o["configuration"] == CFG: print("already complete", a.out); raise SystemExit
    raise RuntimeError("output directory holds another or an unfinished run")
import torch, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup, set_seed
from peft import LoraConfig, get_peft_model
os.makedirs(a.out); json.dump(dict(status="training", configuration=CFG, pid=os.getpid()), open(ST, "w")); set_seed(a.seed); dev = "cpu" if a.cpu else "cuda:0"
R = json.load(open(a.data)); assert len({r["id"] for r in R}) == len(R); tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
if a.loss == "hard": assert all(r["gold"] in (0, 1, 2) for r in R)
assert all(abs(sum(r["q3"]) - 1) < 1e-3 for r in R); LET = [tok.encode(c, add_special_tokens=False) for c in "ABC"]; assert all(len(x) == 1 for x in LET); LET = torch.tensor([x[0] for x in LET], device=dev)
TXT = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in R]
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32 if a.cpu else torch.bfloat16, device_map={"": dev}); m.config.use_cache = False
m = get_peft_model(m, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM"))
for p in m.parameters():
    if p.requires_grad: p.data = p.data.float()          # adapters in full precision, as TRL keeps them
m.enable_input_require_grads(); m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); m.train()
P = [p for p in m.parameters() if p.requires_grad]; opt = torch.optim.AdamW(P, lr=a.lr, weight_decay=0.0); sch = get_cosine_schedule_with_warmup(opt, 20, a.steps)
def losses(lg, b):
    """lg: logits at the answer position. -> mean loss of the batch, and the parts"""
    lp = torch.log_softmax(lg.float(), -1)[:, LET]
    if a.loss == "hard": l = -lp[torch.arange(len(b)), torch.tensor([r["gold"] for r in b], device=dev)].mean(); return l, dict(answer=float(l.detach()))
    q = torch.tensor([r["q3"] for r in b], device=dev); la = -(q * lp).sum(1).mean(); k = [i for i, r in enumerate(b) if r["qd"] is not None]
    dz = torch.log_softmax(lg.float()[:, LET[:2]], -1)[k]; qd = torch.tensor([b[i]["qd"] for i in k], device=dev); ld = -(qd * dz[:, 0] + (1 - qd) * dz[:, 1]).sum() / len(b)
    return la + ld, dict(answer=float(la.detach()), direction=float(ld.detach()))
rng = random.Random(a.seed); order = []; LOG = []; t0 = time.time(); seen = 0
for step in range(1, a.steps + 1):
    while len(order) < a.bs: p_ = list(range(len(R))); rng.shuffle(p_); order += p_
    ix, order = order[:a.bs], order[a.bs:]; b = [R[i] for i in ix]; seen += len(ix); enc = tok([TXT[i] for i in ix], return_tensors="pt", padding=True).to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not a.cpu): lg = m(**enc, logits_to_keep=1).logits[:, -1]
    l, parts = losses(lg, b); assert torch.isfinite(l); l.backward(); gn = float(torch.nn.utils.clip_grad_norm_(P, 1.0)); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
    if step % 10 == 0 or step == 1: LOG.append(dict(step=step, loss=round(float(l.detach()), 4), grad=round(gn, 3), sec=round(time.time() - t0), **{k: round(v, 4) for k, v in parts.items()})); print(LOG[-1], flush=True)
m.save_pretrained(os.path.join(a.out, "adapter")); json.dump(LOG, open(os.path.join(a.out, "log_history.json"), "w"))
json.dump(dict(status="complete", configuration=CFG, rows=len(R), seen=seen, seconds=round(time.time() - t0), final=LOG[-1]), open(ST, "w"), indent=1); print("COMPLETE", a.out, flush=True)
