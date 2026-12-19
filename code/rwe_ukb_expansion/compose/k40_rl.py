#!/usr/bin/env python3
"""MATCH experiment, RL stage (GRPO) on the check-then-answer form. The policy writes its table (every option against every finding) and then the answer.
Questions: k_rl.json = SMALL questions about VALIDATION conditions, whose facts the model was not taught: its table is often wrong or contradictory, and the reward
(answer right = 1, wrong = 0; -0.5 without an answer line or with less than half of the table; optionally + w_proc x share of table cells that agree with the cohort)
teaches it what to do with its own imperfect table. A supervised target cannot do that: the gold table is always consistent.
Start: the check-then-answer SFT model (compose/sft), merged into the base weights. KL penalty to the start model.
Usage: CUDA_VISIBLE_DEVICES=<gpu> python k40_rl.py --tag rl --sft <adapter> [--steps 80] [--w_proc 0]  ->  compose/<tag>/{merged, adapter, trainer_log.jsonl}"""
import os, sys, json, time, argparse, random, inspect
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import kcommon as KC
ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--sft", required=True); ap.add_argument("--data", default="k_rl.json"); ap.add_argument("--steps", type=int, default=80); ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--beta", type=float, default=0.04)
ap.add_argument("--bs", type=int, default=16); ap.add_argument("--groups", type=int, default=16); ap.add_argument("--max_new", type=int, default=96); ap.add_argument("--w_proc", type=float, default=0.0); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
O = KC.HERE + a.tag + "/"; os.makedirs(O, exist_ok=True); MERGED = O + "merged"
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)
if not os.path.exists(MERGED + "/config.json"):
    from peft import PeftModel
    m = AutoModelForCausalLM.from_pretrained(KC.M7, dtype=torch.bfloat16, device_map={"": 0}); m = PeftModel.from_pretrained(m, a.sft).merge_and_unload(); m.save_pretrained(MERGED, safe_serialization=True)
    AutoTokenizer.from_pretrained(KC.M7).save_pretrained(MERGED); del m; torch.cuda.empty_cache(); log("merged", a.sft, "->", MERGED)
tok = AutoTokenizer.from_pretrained(MERGED); tok.padding_side = "left"
rows = json.load(open(KC.HERE + a.data)); train = [dict(prompt=r["messages"][:2], meta=json.dumps(dict(r["meta"], gold=r["gold"]))) for r in rows]; random.Random(a.seed).shuffle(train); log("RL questions", len(train))
from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer
from transformers import TrainerCallback
def text_of(c): return c[0]["content"] if isinstance(c, list) else str(c)
STAT = dict(n=0, right=0.0, bad=0, cells=0.0, ncell=0, cons=0.0, ncons=0)
def reward(completions, meta, **kw):
    out = []
    for c, mj in zip(completions, meta):
        mt = json.loads(mj); t = text_of(c); r = KC.reward(t, mt, mt["gold"], a.w_proc); s = KC.scores(t, mt, mt["gold"]); out.append(r); STAT["n"] += 1; STAT["bad"] += r < 0; STAT["right"] += s["answer"] or 0
        if s["cells"] is not None: STAT["cells"] += s["cells"]; STAT["ncell"] += 1
        if s["consistent"] is not None: STAT["cons"] += s["consistent"]; STAT["ncons"] += 1
    return out
class JsonLog(TrainerCallback):
    def __init__(self, path): self.f = open(path, "a")
    def on_log(self, args, state, control, logs=None, **kw):
        if logs:
            extra = dict(sample_right=STAT["right"] / max(1, STAT["n"]), sample_bad_format=STAT["bad"] / max(1, STAT["n"]), sample_cells_right=STAT["cells"] / max(1, STAT["ncell"]), sample_answer_follows_table=STAT["cons"] / max(1, STAT["ncons"]))
            for k in STAT: STAT[k] = 0 if isinstance(STAT[k], int) else 0.0
            self.f.write(json.dumps(dict(step=state.global_step, time=time.time(), **extra, **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in logs.items()})) + "\n"); self.f.flush()
spg = max(1, a.groups * 8 // a.bs)
cfg = dict(output_dir=O, learning_rate=a.lr, per_device_train_batch_size=a.bs, gradient_accumulation_steps=spg, steps_per_generation=spg, num_generations=8, max_completion_length=a.max_new, temperature=1.0, beta=a.beta,
           bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=1, save_steps=20, save_total_limit=5, max_steps=a.steps, report_to="none",
           remove_unused_columns=False, log_completions=False, warmup_steps=8, lr_scheduler_type="constant_with_warmup", seed=a.seed, dataloader_num_workers=0, disable_dropout=True)
cfg = {k: v for k, v in cfg.items() if k in set(inspect.signature(GRPOConfig.__init__).parameters)}
peft = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
json.dump(dict(vars(a), n_train=len(train), merged=MERGED, config={k: str(v) for k, v in cfg.items()}), open(O + "run_config.json", "w"), indent=1); log("GRPO (check-then-answer) on", len(train), "questions;", a.groups, "questions x 8 replies per step; process weight", a.w_proc)
tr = GRPOTrainer(model=MERGED, reward_funcs=[reward], args=GRPOConfig(**cfg), train_dataset=Dataset.from_list(train), processing_class=tok, peft_config=peft, callbacks=[JsonLog(O + "trainer_log.jsonl")])
tr.train(); tr.save_model(O + "adapter"); log("saved", O + "adapter")
