#!/usr/bin/env python3
"""CPT knowledge injection, one-stage MIXED training (2026-12-03; data from c10_build_inject.py). Rows = the 9,592 training questions of the main model in the
chat template with loss on every token (exactly the F3 arm of the format ladder, which matches SFT in direction: -0.7 [-2.1, +0.9]) + region-D evidence text
(variant P profiles or C comparisons; training entities + the IN half of the test entities). Same LoRA and schedule as train_format.py (r 32, alpha 64,
lr 1e-4, batch 32, 2 epochs, cosine, warmup 20, seed 0). Baseline: F3 (same QA rows, no evidence text).
Usage: CUDA_VISIBLE_DEVICES=<gpu> python train_inject.py --variant P --out runs/mixP"""
import json, argparse, inspect, random, os, ast
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--variant", choices=["P", "C", "PC"], required=True); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-qa", action="store_true", help="evidence text only (no QA rows)"); a = ap.parse_args()
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; W = B + "cpt_focus_v1/why_cpt/"; M = "/path/to/scratch/models/Qwen2.5-7B-Instruct"; OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(M)
def msgs(m): return ast.literal_eval(m) if isinstance(m, str) else m
QA = [] if a.no_qa else [dict(text=tok.apply_chat_template(msgs(q["messages"]), tokenize=False)) for q in json.load(open(B + "data/sft_joint.json"))]
EV = []
for v in a.variant if a.variant != "PC" else "PC":
    EV += [dict(text=r["text"]) for r in json.load(open(W + f"data/inject_{v}.json"))]
rows = QA + EV; random.Random(a.seed).shuffle(rows)
import torch
from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
cfg = dict(output_dir=str(OUT), num_train_epochs=2.0, per_device_train_batch_size=32, gradient_accumulation_steps=1, learning_rate=1e-4, lr_scheduler_type="cosine", warmup_steps=20, bf16=True, logging_steps=10,
           save_strategy="no", report_to="none", gradient_checkpointing=True, max_length=640, seed=a.seed, data_seed=a.seed, dataloader_num_workers=0,
           assistant_only_loss=False, completion_only_loss=False)
cfg = {k: v for k, v in cfg.items() if k in set(inspect.signature(SFTConfig.__init__).parameters)}
peft = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
json.dump(dict(variant=a.variant, no_qa=a.no_qa, rows=len(rows), qa_rows=len(QA), evidence_rows=len(EV), example_qa=QA[0]["text"] if QA else None, example_ev=EV[0]["text"], config={k: str(v) for k, v in cfg.items()}), open(OUT / "run_config.json", "w"), indent=1)
tr = SFTTrainer(model=M, args=SFTConfig(**cfg), train_dataset=Dataset.from_list(rows), processing_class=tok, peft_config=peft)
tr.train(); tr.save_model(str(OUT / "adapter")); json.dump(tr.state.log_history, open(OUT / "log_history.json", "w")); print("saved", OUT / "adapter", flush=True)
