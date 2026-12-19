#!/usr/bin/env python3
"""Deeper questions, step 3b — supervised training with the effect-modification questions of the TRAINING entities. LoRA on Qwen2.5-7B-Instruct, same settings as kgx/k41_sft.py.
  --mix plus   the strict training set of the other question sets + the effect-modification training questions
  --mix sub    the effect-modification training questions only
Usage: CUDA_VISIBLE_DEVICES=0 python subgroup/s31_sft.py --mix plus|sub --out NAME  ->  out/subgroup/<NAME>/adapter"""
import sys, os, json, argparse, inspect, random, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import subenv as E
K = E.K
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--mix", default="plus"); ap.add_argument("--out", required=True); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--min_steps", type=int, default=260); a = ap.parse_args()
from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
from transformers import AutoTokenizer
OUT = E.OUT + a.out + "/"; os.makedirs(OUT, exist_ok=True); tok = AutoTokenizer.from_pretrained(a.model); sub = E.questions("train"); qs = (K.train_set() if a.mix == "plus" else []) + sub; random.Random(0).shuffle(qs); epochs = float(min(6, max(2, math.ceil(a.min_steps * 32 / len(qs)))))
rows = [dict(messages=K.prompt(q, "none") + [{"role": "assistant", "content": "ABC"[q["gold"]]}]) for q in qs]; print("training questions", len(rows), "| of which effect modification", len(sub), "| epochs", epochs, "| mix", a.mix, flush=True)
cfg = dict(output_dir=OUT, num_train_epochs=epochs, per_device_train_batch_size=32, gradient_accumulation_steps=1, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=20, bf16=True, logging_steps=10, save_strategy="no", report_to="none",
           gradient_checkpointing=True, assistant_only_loss=True, max_length=640, seed=0, dataloader_num_workers=0)
cfg = {k: v for k, v in cfg.items() if k in set(inspect.signature(SFTConfig.__init__).parameters)}
peft = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
tr = SFTTrainer(model=a.model, args=SFTConfig(**cfg), train_dataset=Dataset.from_list(rows), processing_class=tok, peft_config=peft); tr.train(); tr.save_model(OUT + "adapter"); json.dump(tr.state.log_history, open(OUT + "log.json", "w")); print("saved adapter", OUT + "adapter")
