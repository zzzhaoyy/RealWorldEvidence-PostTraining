#!/usr/bin/env python3
"""Why does CPT help so little? Part 4: which part of 'SFT format' matters. Same 9,592 training questions and verified answers as SFT (data/sft_joint.json),
same LoRA and schedule as frozen_scripts/train_stage.py (r 32, alpha 64, lr 1e-4, batch 32, 2 epochs, cosine, warmup 20, seed 0); only the presentation changes.
  F1  plain text (no chat template): question, the listed options A / B / C, 'Answer (A, B or C): X'; loss on every token (= CPT on question-answer text)
  F2  the same plain text, loss on the answer letter only
  F3  chat template exactly as SFT, but loss on every token (system, question and answer)
  F0  (2026-12-03) plain text as F1 with the two candidates and 'no clear difference' listed, but WITHOUT letters: the answer is the option written out; loss on
      every token. Separates 'the candidates are in the text before the answer' (missing in X3) from 'the answer is a letter' (F1).
Already run: SFT = chat template + loss on the answer only; X3 = question + answer in words, no options, plain text, loss on every token.
Usage: CUDA_VISIBLE_DEVICES=<gpu> python train_format.py --variant F1 --out runs/F1_text_qa_all"""
import json, argparse, inspect, random, os
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--variant", choices=["F0", "F1", "F2", "F3"], required=True); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; M = "/path/to/scratch/models/Qwen2.5-7B-Instruct"; OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
S = json.load(open(B + "data/sft_joint.json")); random.Random(a.seed).shuffle(S)
def plain(q): return q["messages"][1]["content"]          # 'question\n\nOptions:\nA. ..\nB. ..\nC. no clear difference\n\nAnswer (A, B or C):'
def words(q):
    head, rest = plain(q).split("\n\nOptions:\n"); o = [l[3:] for l in rest.split("\n\n")[0].split("\n")]; assert len(o) == 3 and o[2] == "no clear difference", o
    return head + "\n\nOptions:\n" + "\n".join("- " + x for x in o) + "\n\nAnswer: " + o["ABC".index(q["messages"][-1]["content"])]
if a.variant == "F0": rows = [dict(text=words(q)) for q in S]
elif a.variant == "F1": rows = [dict(text=plain(q) + " " + q["messages"][-1]["content"]) for q in S]
elif a.variant == "F2": rows = [dict(prompt=plain(q), completion=" " + q["messages"][-1]["content"]) for q in S]
else: rows = [dict(messages=q["messages"]) for q in S]
import torch
from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(M)
cfg = dict(output_dir=str(OUT), num_train_epochs=2.0, per_device_train_batch_size=32, gradient_accumulation_steps=1, learning_rate=1e-4, lr_scheduler_type="cosine", warmup_steps=20, bf16=True, logging_steps=10,
           save_strategy="no", report_to="none", gradient_checkpointing=True, max_length=640, seed=a.seed, data_seed=a.seed, dataloader_num_workers=0,
           assistant_only_loss=False, completion_only_loss=(a.variant == "F2"))
cfg = {k: v for k, v in cfg.items() if k in set(inspect.signature(SFTConfig.__init__).parameters)}
peft = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
json.dump(dict(variant=a.variant, rows=len(rows), example=rows[0], config={k: str(v) for k, v in cfg.items()}), open(OUT / "run_config.json", "w"), indent=1)
tr = SFTTrainer(model=M, args=SFTConfig(**cfg), train_dataset=Dataset.from_list(rows), processing_class=tok, peft_config=peft)
tr.train(); tr.save_model(str(OUT / "adapter")); json.dump(tr.state.log_history, open(OUT / "log_history.json", "w")); print("saved", OUT / "adapter", flush=True)
