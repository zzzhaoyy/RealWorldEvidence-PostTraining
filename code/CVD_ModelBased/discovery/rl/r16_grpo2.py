#!/usr/bin/env python3
"""RL feasibility trial — GRPO on the offline environment. Reward of a completion = rlenv.reward (sum of held-out rewards of the claims the formula submits from the K candidates the policy chose to compute).
Usage: CUDA_VISIBLE_DEVICES=0 python rl/r06_grpo.py --run <name> [--model <base or merged SFT dir>] [--max_steps 200] [--smoke]"""
import sys, os, json, time, argparse, inspect
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import rlenv2 as R
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--max_steps", type=int, default=200); ap.add_argument("--num_generations", type=int, default=8)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--accum", type=int, default=2); ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--menus", type=int, default=24); ap.add_argument("--temp", type=float, default=1.0); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer
from transformers import AutoTokenizer, TrainerCallback
OUT = R.OUT + f"runs/{R.TAG}{a.run}/"; os.makedirs(OUT, exist_ok=True)
tasks = [t for t in R.make_tasks("train", a.menus, seed=1) if max(x[0] for x in t["menu"]["m"]) - min(x[0] for x in t["menu"]["m"]) > 0.2]     # menus where the choice matters (other entities and other menus than in evaluation)
if a.smoke: tasks = tasks[:16]
import random; random.Random(0).shuffle(tasks)
ds = Dataset.from_list([dict(prompt=t["prompt"], menu=json.dumps(t["menu"])) for t in tasks])
def text_of(c): return c[0]["content"] if isinstance(c, list) else str(c)
def r_episode(completions, menu, **kw): return [R.reward(text_of(c), json.loads(m)) for c, m in zip(completions, menu)]
class JsonLog(TrainerCallback):
    def __init__(self, path): self.f = open(path, "a")
    def on_log(self, args, state, control, logs=None, **kw):
        if logs: self.f.write(json.dumps(dict(step=state.global_step, time=time.time(), **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in logs.items()})) + "\n"); self.f.flush()
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
cfg = dict(output_dir=OUT, learning_rate=a.lr, per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.accum, num_generations=a.num_generations, max_completion_length=40, temperature=a.temp, beta=0.0, disable_dropout=True, bf16=True, gradient_checkpointing=True,
           logging_steps=1, save_steps=100, save_total_limit=8, max_steps=2 if a.smoke else a.max_steps, report_to="none", remove_unused_columns=False, log_completions=False, warmup_steps=5, lr_scheduler_type="constant_with_warmup", seed=0,
           dataloader_num_workers=0, gradient_checkpointing_kwargs={"use_reentrant": False})
cfg = {k: v for k, v in cfg.items() if k in set(inspect.signature(GRPOConfig.__init__).parameters)}
peft = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
trainer = GRPOTrainer(model=a.model, reward_funcs=[r_episode], args=GRPOConfig(**cfg), train_dataset=ds, processing_class=tok, peft_config=peft, callbacks=[JsonLog(OUT + "trainer_log.jsonl")])
json.dump(dict(vars(a), n_train=len(tasks), config={k: str(v) for k, v in cfg.items()}), open(OUT + "run_config.json", "w"), indent=1)
trainer.train(); trainer.save_model(OUT + "final"); print("saved", OUT, flush=True)
