#!/usr/bin/env python3
"""MIMIC-IV, step 7 — training arms. LoRA on Qwen2.5-7B-Instruct, the same settings as the UK Biobank runs (r 32, alpha 64, batch 32, lr 1e-4, cosine).
  --data qa          supervised: MIMIC comparison questions of the training conditions -> the answer letter (loss on the letter only)
  --data qa,ukb      the same plus the strict UK Biobank training set (two cohorts in one run)
  --data cpt_train   continued pre-training on the evidence sentences of the training conditions (plain text, loss on every token; three wordings per effect, --cpt_epochs passes)
  --data cpt_inj     continued pre-training on the evidence sentences of the training AND the test conditions
  --init DIR         start from an existing adapter and keep training it (used for 'pre-training, then questions')
Usage: CUDA_VISIBLE_DEVICES=0 python mimic/m31_train.py --data qa --out sft_qa   ->  out/mimic/<out>/adapter"""
import sys, os, json, argparse, inspect, random, math
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import menv as E
ap = argparse.ArgumentParser(); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--data", required=True); ap.add_argument("--init", default=""); ap.add_argument("--out", required=True); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--min_steps", type=int, default=260); ap.add_argument("--cpt_epochs", type=float, default=3.0); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
import torch
from datasets import Dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer
from transformers import AutoTokenizer
OUT = E.OUT + a.out + "/"; os.makedirs(OUT, exist_ok=True); tok = AutoTokenizer.from_pretrained(a.model); parts = a.data.split(","); text = parts[0].startswith("cpt")
if text:
    rows = [dict(text=s) for s in json.load(open(E.OUT + f"corpus_{parts[0][4:]}.json"))]; epochs = a.cpt_epochs; print("evidence sentences", len(rows), "| passes", epochs, flush=True)
else:
    qs = E.questions("train"); n_m = len(qs); msgs = [E.prompt(q) + [{"role": "assistant", "content": "ABC"[q["gold"]]}] for q in qs]
    if "ukb" in parts:
        sys.path.insert(0, os.path.join(E.ROOT, "kgx")); import kgenv as K
        assert K.SYS["none"] == E.SYS; uk = K.train_set(); msgs += [K.prompt(q, "none") + [{"role": "assistant", "content": "ABC"[q["gold"]]}] for q in uk]
    random.Random(0).shuffle(msgs); rows = [dict(messages=x) for x in msgs]; epochs = float(min(6, max(2, math.ceil(a.min_steps * 32 / len(rows))))); print("training questions", len(rows), "| of which MIMIC", n_m, "| epochs", epochs, flush=True)
cfg = dict(output_dir=OUT, num_train_epochs=epochs, per_device_train_batch_size=32, gradient_accumulation_steps=1, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_steps=20, bf16=True, logging_steps=10, save_strategy="no", report_to="none",
           gradient_checkpointing=True, assistant_only_loss=not text, max_length=640 if not text else 160, seed=0, dataloader_num_workers=0)
if a.smoke: cfg.update(max_steps=3)
if a.init: cfg.update(gradient_checkpointing_kwargs={"use_reentrant": False})
cfg = {k: v for k, v in cfg.items() if k in set(inspect.signature(SFTConfig.__init__).parameters)}
if a.init:
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0}); m = PeftModel.from_pretrained(m, a.init, is_trainable=True); m.enable_input_require_grads()
    print("continuing adapter", a.init, "| trainable parameters", sum(p.numel() for p in m.parameters() if p.requires_grad), flush=True); tr = SFTTrainer(model=m, args=SFTConfig(**cfg), train_dataset=Dataset.from_list(rows), processing_class=tok)
else:
    peft = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
    tr = SFTTrainer(model=a.model, args=SFTConfig(**cfg), train_dataset=Dataset.from_list(rows), processing_class=tok, peft_config=peft)
tr.train(); tr.save_model(OUT + "adapter"); json.dump(tr.state.log_history, open(OUT + "log.json", "w")); print("saved adapter", OUT + "adapter", "| final logged loss", [h.get("loss") for h in tr.state.log_history if "loss" in h][-1:], flush=True)
