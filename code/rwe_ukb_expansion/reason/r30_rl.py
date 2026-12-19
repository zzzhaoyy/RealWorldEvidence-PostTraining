#!/usr/bin/env python3
"""Reason-then-answer, step 3: GRPO on the reason-then-answer form. The policy writes a short reasoning passage and then 'Answer: X'; only the final answer is rewarded
(1 right, 0 wrong, -0.5 no answer line, -0.25 an answer with fewer than 15 words of reasoning). This is the form of RL in which the literature reports gains on unseen cases.
Start: the reasoning SFT model (r20: SFT on self-written passages whose answer was right), merged into the base weights.
Questions: exactly the 3,984 training-entity questions of the letter-only RL run (rl_v2) and of its supervised control (sft_hard) - downstream/train/rl_set_labels.json -
so the three runs see the same new questions and differ in what is done with them. KL penalty to the start model as in rl_v2.
Usage: CUDA_VISIBLE_DEVICES=<gpu> python r30_rl.py --tag rl_r1 --sft <adapter dir> [--steps 100]  ->  reason/<tag>/{merged, adapter, trainer_log.jsonl, run_config.json}"""
import os, sys, json, time, argparse, random, inspect
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import rcommon as R
ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--sft", required=True); ap.add_argument("--steps", type=int, default=100); ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--beta", type=float, default=0.04)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--groups", type=int, default=32, help="questions per optimiser step (8 passages each)"); ap.add_argument("--max_new", type=int, default=200); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
O = R.HERE + a.tag + "/"; os.makedirs(O, exist_ok=True); MERGED = O + "merged"
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)
if not os.path.exists(MERGED + "/config.json"):
    from peft import PeftModel
    m = AutoModelForCausalLM.from_pretrained(R.M7, dtype=torch.bfloat16, device_map={"": 0}); m = PeftModel.from_pretrained(m, a.sft).merge_and_unload(); m.save_pretrained(MERGED, safe_serialization=True)
    AutoTokenizer.from_pretrained(R.M7).save_pretrained(MERGED); del m; torch.cuda.empty_cache(); log("merged", a.sft, "->", MERGED)
tok = AutoTokenizer.from_pretrained(MERGED); tok.padding_side = "left"
rows = json.load(open(R.B + "downstream/train/rl_set_labels.json")); train = [dict(prompt=R.to_reason(r["messages"]), gold=int("ABC".index(r["messages"][-1]["content"]))) for r in rows]; random.Random(a.seed).shuffle(train)
log("RL questions", len(train), "| gold A/B/none", [sum(t["gold"] == k for t in train) for k in range(3)])
from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer
from transformers import TrainerCallback
def text_of(c): return c[0]["content"] if isinstance(c, list) else str(c)
STAT = dict(n=0, right=0, noans=0, short=0, words=0)
def reward(completions, gold, **kw):
    out = []
    for c, g in zip(completions, gold):
        t = text_of(c); r = R.reward_of(t, g); out.append(r); STAT["n"] += 1; STAT["right"] += r == 1.0; STAT["noans"] += r == -0.5; STAT["short"] += r == -0.25; STAT["words"] += len(t.split())
    return out
class JsonLog(TrainerCallback):
    def __init__(self, path): self.f = open(path, "a")
    def on_log(self, args, state, control, logs=None, **kw):
        if logs:
            n = max(1, STAT["n"]); extra = dict(sample_right=STAT["right"] / n, sample_no_answer=STAT["noans"] / n, sample_short=STAT["short"] / n, sample_words=STAT["words"] / n)
            for k in STAT: STAT[k] = 0
            self.f.write(json.dumps(dict(step=state.global_step, time=time.time(), **extra, **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in logs.items()})) + "\n"); self.f.flush()
spg = max(1, a.groups * 8 // a.bs)
cfg = dict(output_dir=O, learning_rate=a.lr, per_device_train_batch_size=a.bs, gradient_accumulation_steps=spg, steps_per_generation=spg, num_generations=8, max_completion_length=a.max_new, temperature=1.0, beta=a.beta,
           bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=1, save_steps=50, save_total_limit=4, max_steps=a.steps, report_to="none",
           remove_unused_columns=False, log_completions=False, warmup_steps=10, lr_scheduler_type="constant_with_warmup", seed=a.seed, dataloader_num_workers=0, disable_dropout=True)
cfg = {k: v for k, v in cfg.items() if k in set(inspect.signature(GRPOConfig.__init__).parameters)}
peft = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
json.dump(dict(vars(a), n_train=len(train), merged=MERGED, config={k: str(v) for k, v in cfg.items()}), open(O + "run_config.json", "w"), indent=1); log("GRPO (reason-then-answer) on", len(train), "questions;", a.groups, "questions x 8 passages per step")
tr = GRPOTrainer(model=MERGED, reward_funcs=[reward], args=GRPOConfig(**cfg), train_dataset=Dataset.from_list(train), processing_class=tok, peft_config=peft, callbacks=[JsonLog(O + "trainer_log.jsonl")])
tr.train(); tr.save_model(O + "adapter"); log("saved", O + "adapter")
