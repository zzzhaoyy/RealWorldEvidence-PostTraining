#!/usr/bin/env python3
"""RL feasibility trial — supervised warm start. The policy imitates a best set in hindsight (rlenv.oracle_picks) on the training entities:
it learns the answer format and whatever regularities of pay-off transfer across entities. LoRA on Qwen2.5-7B-Instruct, loss on the answer only.
Usage: CUDA_VISIBLE_DEVICES=0 python rl/r05_sft.py [--menus 60] [--epochs 2]  ->  out/rl/sft/adapter (and a merged copy for GRPO under --merged)"""
import sys, os, json, argparse, inspect
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rlenv2 as R
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--menus", type=int, default=24); ap.add_argument("--epochs", type=float, default=2.0); ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--merged", default="/path/to/scratch/models/rl_tmp/rvd_sft2_merged"); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
import torch
from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
from transformers import AutoTokenizer, AutoModelForCausalLM
OUT = R.OUT + "sft2/"; os.makedirs(OUT, exist_ok=True); tok = AutoTokenizer.from_pretrained(a.model); tasks = [t for t in R.make_tasks("train", a.menus, seed=0) if R.value(R.oracle_picks(t["menu"]), t["menu"]) >= 0.2]     # only menus where something pays: elsewhere the "best set" is arbitrary
if a.smoke: tasks = tasks[:32]
rows = [dict(messages=t["prompt"] + [{"role": "assistant", "content": json.dumps([i + 1 for i in R.oracle_picks(t["menu"])], separators=(",", ""))}]) for t in tasks]
print("SFT examples", len(rows), "| example target", rows[0]["messages"][-1]["content"], flush=True)
cfg = dict(output_dir=OUT, num_train_epochs=a.epochs, per_device_train_batch_size=16, gradient_accumulation_steps=1, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=20, bf16=True, logging_steps=10, save_strategy="no", report_to="none",
           gradient_checkpointing=True, assistant_only_loss=True, max_length=1024, seed=0, dataloader_num_workers=0)
cfg = {k: v for k, v in cfg.items() if k in set(inspect.signature(SFTConfig.__init__).parameters)}
peft = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
tr = SFTTrainer(model=a.model, args=SFTConfig(**cfg), train_dataset=Dataset.from_list(rows), processing_class=tok, peft_config=peft); tr.train(); tr.save_model(OUT + "adapter")
json.dump([{k: v for k, v in h.items()} for h in tr.state.log_history], open(OUT + "log.json", "w")); print("saved adapter", OUT + "adapter", flush=True)
if a.merged and not a.smoke:
    from peft import PeftModel
    del tr; torch.cuda.empty_cache(); m = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map={"": 0}); m = PeftModel.from_pretrained(m, OUT + "adapter").merge_and_unload()
    os.makedirs(a.merged, exist_ok=True); m.save_pretrained(a.merged); tok.save_pretrained(a.merged); print("merged model", a.merged, flush=True)
