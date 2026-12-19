#!/usr/bin/env python3
"""Judgement task — supervised training on the comparison questions of the TRAINING entities (answers verified in held-out regions). LoRA on Qwen2.5-7B-Instruct.
Usage: CUDA_VISIBLE_DEVICES=0 python rl/r52_judge_sft.py [--epochs 2] [--out judge_sft]"""
import sys, os, json, argparse, inspect, random
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import judgeenv as J
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--epochs", type=float, default=2.0); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--out", default="judge_sft"); ap.add_argument("--fams", default=""); ap.add_argument("--entities", type=int, default=0); ap.add_argument("--mask", action="store_true"); a = ap.parse_args()
from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
from transformers import AutoTokenizer
OUT = J.OUT + a.out + "/"; os.makedirs(OUT, exist_ok=True); tok = AutoTokenizer.from_pretrained(a.model); qs = [q for q in J.questions("train") if not a.fams or q["fam"] in a.fams.split(",")]
if a.entities:                      # learning curve: only the first N training entities of a fixed random order
    order = sorted({q["pid"] for q in qs}); random.Random(11).shuffle(order); keep = set(order[:a.entities]); qs = [q for q in qs if q["pid"] in keep]
if a.mask: qs = [J.masked(q) for q in qs]      # control: the entity's name is hidden during training
random.Random(0).shuffle(qs)
if a.entities: a.epochs = float(min(6, max(2, -(-160 * 32 // len(qs)))))    # small sets get more passes (at most 6) so that every run takes a comparable number of steps
rows = [dict(messages=J.prompt(q) + [{"role": "assistant", "content": "ABC"[q["gold"]]}]) for q in qs]; print("SFT examples", len(rows), "entities", len({q["pid"] for q in qs}), flush=True)
cfg = dict(output_dir=OUT, num_train_epochs=a.epochs, per_device_train_batch_size=32, gradient_accumulation_steps=1, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=20, bf16=True, logging_steps=10, save_strategy="no", report_to="none",
           gradient_checkpointing=True, assistant_only_loss=True, max_length=512, seed=0, dataloader_num_workers=0)
cfg = {k: v for k, v in cfg.items() if k in set(inspect.signature(SFTConfig.__init__).parameters)}
peft = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
tr = SFTTrainer(model=a.model, args=SFTConfig(**cfg), train_dataset=Dataset.from_list(rows), processing_class=tok, peft_config=peft); tr.train(); tr.save_model(OUT + "adapter"); json.dump(tr.state.log_history, open(OUT + "log.json", "w")); print("saved adapter", OUT + "adapter", flush=True)
