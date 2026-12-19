#!/usr/bin/env python3
"""Supervised continuation MATCHED to g30_rl.py (audit 2026-12-12, T2 / R04).
The earlier control (train_free.py --init) kept training the SFT model's own rank-32 adapter with a cosine schedule, 20 warm-up steps and LoRA dropout 0.05, while RL
merged that adapter into the weights and trained a NEW rank-32 adapter with a constant schedule, 10 warm-up steps and no dropout. The two arms differed in the space
of updates and in the optimiser settings, not only in the objective.
Here the control starts from the SAME merged model (checked against merge_manifest.json), trains a NEW adapter with the SAME LoRA shape (r 32, alpha 64, dropout 0, the same
seven module kinds), the same learning rate, schedule (constant after 10 warm-up steps), number of optimiser steps and seed, and sees the same number of questions per
step (32; RL: 32 questions x 8 sampled replies). What differs is the objective: cross-entropy on the point estimate here, the graded reward with a KL penalty there.
Usage: python g33_sup_matched.py --tag TAG --sft ADAPTER --merged DIR --data num_all3.json [--steps 50 --lr 2e-5 --seed 0]  ->  graded/<tag>/{adapter, run_config.json}"""
import os, sys, json, time, argparse, random, hashlib, inspect
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gcommon as C
ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--sft", required=True); ap.add_argument("--merged", required=True); ap.add_argument("--data", required=True)
ap.add_argument("--steps", type=int, default=50); ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--questions-per-step", type=int, default=32); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
O = C.HERE + a.tag + "/"; MERGED = a.merged.rstrip("/"); os.makedirs(O, exist_ok=True); assert not os.path.exists(O + "run_config.json"), "this tag already has a run: choose a new tag"
mf = json.load(open(MERGED + "/merge_manifest.json")); assert mf["adapter_sha256"] == sha(a.sft + "/adapter_model.safetensors"), "merged start model does not match --sft"
src = json.load(open(C.HERE + a.data)); assert all(r["form"] == "num" and r["messages"][-1]["role"] == "assistant" and r["messages"][-1]["content"] and "reward_se" in r for r in src)
rows = [{"messages": r["messages"]} for r in src]; random.Random(a.seed).shuffle(rows)          # the order of g30_rl.py (same seed, same shuffle of the same file)
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
tok = AutoTokenizer.from_pretrained(MERGED); model = AutoModelForCausalLM.from_pretrained(MERGED, dtype=torch.bfloat16, device_map={"": 0})
cfg = dict(output_dir=O, max_steps=a.steps, per_device_train_batch_size=a.questions_per_step, gradient_accumulation_steps=1, learning_rate=a.lr, lr_scheduler_type="constant_with_warmup", warmup_steps=10, bf16=True,
           gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=1, save_strategy="no", report_to="none", assistant_only_loss=True, max_length=640, seed=a.seed, data_seed=a.seed, dataloader_num_workers=0)
sup = set(inspect.signature(SFTConfig.__init__).parameters); assert {"assistant_only_loss", "max_length"} <= sup; cfg = {k: v for k, v in cfg.items() if k in sup}
peft = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
json.dump(dict(vars(a), n_train=len(rows), merged=MERGED, config={k: str(v) for k, v in cfg.items()}, data_sha256=sha(C.HERE + a.data), script_sha256=sha(os.path.abspath(__file__)), sft_adapter_sha256=mf["adapter_sha256"],
               lora=dict(r=32, lora_alpha=64, lora_dropout=0.0, new_adapter_on_merged_start=True)), open(O + "run_config.json", "w"), indent=1)
tr = SFTTrainer(model=model, args=SFTConfig(**cfg), train_dataset=Dataset.from_list(rows), processing_class=tok, peft_config=peft)
tr.train(); tr.save_model(O + "adapter"); json.dump(tr.state.log_history, open(O + "log_history.json", "w")); print(time.strftime("%H:%M:%S"), "saved", O + "adapter", "steps", tr.state.global_step, flush=True)
