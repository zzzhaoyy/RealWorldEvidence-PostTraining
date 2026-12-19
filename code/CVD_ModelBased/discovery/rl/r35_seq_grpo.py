#!/usr/bin/env python3
"""RL trial v3 — GRPO on single decisions of the sequential task. A training sample is a state (entity, scores seen so far, remaining targets); the policy names the next query;
reward = the held-out reward of that target (an already queried or invalid number: -1.5). Eight sampled answers to the same state are compared with each other.
States come from histories of good and of random play on the TRAINING entities (seqenv.states), other menus than the supervised ones.
Usage: CUDA_VISIBLE_DEVICES=0 python rl/r35_seq_grpo.py --run <name> [--model <base or merged SFT>] [--max_steps 300] [--temp 1.2]"""
import sys, os, json, time, argparse, inspect, random
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import seqenv as E
ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--model", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); ap.add_argument("--max_steps", type=int, default=300); ap.add_argument("--num_generations", type=int, default=8)
ap.add_argument("--bs", type=int, default=32); ap.add_argument("--accum", type=int, default=2); ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--menus", type=int, default=24); ap.add_argument("--temp", type=float, default=1.2); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer
from transformers import AutoTokenizer, TrainerCallback
OUT = E.OUT + f"runs/{E.TAG}{a.run}/"; os.makedirs(OUT, exist_ok=True)
sts = E.states(E.make_tasks("train", a.menus, seed=1), seed=1); random.Random(0).shuffle(sts); sts = sts[:16] if a.smoke else sts[:6000]
ds = Dataset.from_list([dict(prompt=E.prompt(s["task"], s["seen"]), info=json.dumps(dict(r=s["task"]["r"], seen=s["seen"]))) for s in sts])
def text_of(c): return c[0]["content"] if isinstance(c, list) else str(c)
def r_pick(completions, info, **kw):
    out = []
    for c, inf in zip(completions, info):
        d = json.loads(inf); i = E.parse(text_of(c), dict(target=d["r"]), d["seen"]); out.append(-1.5 if i is None else float(d["r"][i]))
    return out
class JsonLog(TrainerCallback):
    def __init__(self, path): self.f = open(path, "a")
    def on_log(self, args, state, control, logs=None, **kw):
        if logs: self.f.write(json.dumps(dict(step=state.global_step, time=time.time(), **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in logs.items()})) + "\n"); self.f.flush()
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"
cfg = dict(output_dir=OUT, learning_rate=a.lr, per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.accum, num_generations=a.num_generations, max_completion_length=6, temperature=a.temp, beta=0.0, disable_dropout=True, bf16=True, gradient_checkpointing=True,
           logging_steps=1, save_steps=80, save_total_limit=8, max_steps=2 if a.smoke else a.max_steps, report_to="none", remove_unused_columns=False, log_completions=False, warmup_steps=5, lr_scheduler_type="constant_with_warmup", seed=0,
           dataloader_num_workers=0, gradient_checkpointing_kwargs={"use_reentrant": False})
cfg = {k: v for k, v in cfg.items() if k in set(inspect.signature(GRPOConfig.__init__).parameters)}
peft = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
trainer = GRPOTrainer(model=a.model, reward_funcs=[r_pick], args=GRPOConfig(**cfg), train_dataset=ds, processing_class=tok, peft_config=peft, callbacks=[JsonLog(OUT + "trainer_log.jsonl")])
json.dump(dict(vars(a), n_states=len(sts), config={k: str(v) for k, v in cfg.items()}), open(OUT + "run_config.json", "w"), indent=1)
trainer.train(); trainer.save_model(OUT + "final"); print("saved", OUT, flush=True)
