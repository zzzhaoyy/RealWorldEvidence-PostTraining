#!/usr/bin/env python3
"""RL trial v3 — supervised warm start on the sequential task: given the entity, the scores seen so far and the remaining targets, name a good next query in hindsight (seqenv.soft_best) on the TRAINING entities.
Usage: CUDA_VISIBLE_DEVICES=0 python rl/r33_seq_sft.py [--n 4000] [--epochs 2]  ->  out/rl/seq_sft/adapter and a merged copy"""
import sys, os, json, argparse, inspect, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import seqenv as E
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--menus", type=int, default=24); ap.add_argument("--n", type=int, default=4000); ap.add_argument("--epochs", type=float, default=2.0)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--out", default="seq_sft"); ap.add_argument("--merged", default="/path/to/scratch/models/rl_tmp/rvd_seq_sft_merged"); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
import torch
from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
from transformers import AutoTokenizer, AutoModelForCausalLM
OUT = E.OUT + a.out + "/"; os.makedirs(OUT, exist_ok=True); tok = AutoTokenizer.from_pretrained(a.model); sts = E.states(E.make_tasks("train", a.menus, seed=0), seed=0); rnd = random.Random(0); rnd.shuffle(sts); sts = sts[:32 if a.smoke else a.n]
rows = [dict(messages=E.prompt(s["task"], s["seen"]) + [{"role": "assistant", "content": str(E.soft_best(s["task"], s["seen"], rnd) + 1)}]) for s in sts]
print("SFT examples", len(rows), "| entities", len({s["task"]["pid"] for s in sts}), "| example:", rows[0]["messages"][1]["content"][-260:].replace("\n", " / "), "->", rows[0]["messages"][-1]["content"], flush=True)
cfg = dict(output_dir=OUT, num_train_epochs=a.epochs, per_device_train_batch_size=16, gradient_accumulation_steps=1, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=20, bf16=True, logging_steps=10, save_strategy="no", report_to="none",
           gradient_checkpointing=True, assistant_only_loss=True, max_length=1536, seed=0, dataloader_num_workers=0)
cfg = {k: v for k, v in cfg.items() if k in set(inspect.signature(SFTConfig.__init__).parameters)}
peft = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
tr = SFTTrainer(model=a.model, args=SFTConfig(**cfg), train_dataset=Dataset.from_list(rows), processing_class=tok, peft_config=peft); tr.train(); tr.save_model(OUT + "adapter")
json.dump(tr.state.log_history, open(OUT + "log.json", "w")); print("saved adapter", OUT + "adapter", flush=True)
if a.merged and not a.smoke:
    from peft import PeftModel
    del tr; torch.cuda.empty_cache(); m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0}); m = PeftModel.from_pretrained(m, OUT + "adapter").merge_and_unload()
    os.makedirs(a.merged, exist_ok=True); m.save_pretrained(a.merged); tok.save_pretrained(a.merged); print("merged model", a.merged, flush=True)
