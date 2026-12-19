#!/usr/bin/env python3
"""Graded-reward RL (GRPO) on the number and list forms. Unlike the letter questions, the reward here has degrees: a number is scored by its distance from the held-out
estimate (1 exact -> 0 at the family tolerance), a list by the summed true effect of the three chosen targets relative to the best three; an unparsable reply gets -0.5.
(Borrowed from Dementia-R1: tolerance rewards on verifiable clinical indices; Cell-o1 / GO-F1 rewards: partial credit on set-valued answers.)
Start: the SFT model trained on the SFT half of the training questions (merged into the base weights). RL questions: the OTHER half (mix_rl.json), the same questions the
supervised control continues on. KL penalty to the start model.
Usage: CUDA_VISIBLE_DEVICES=<gpu> python g30_rl.py --tag rl1 --sft <adapter> [--steps 100] [--data mix_rl.json]  ->  graded/<tag>/{merged, adapter, trainer_log.jsonl}"""
import os, sys, json, time, argparse, random, inspect
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gcommon as C
ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--sft", required=True); ap.add_argument("--data", default="mix_rl.json"); ap.add_argument("--steps", type=int, default=100); ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--beta", type=float, default=0.04); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--groups", type=int, default=32); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--temperature", type=float, default=1.0)
ap.add_argument("--merged", default="", help="a merged start model whose merge_manifest.json (g24_verify_merged.py) names the adapter given in --sft"); ap.add_argument("--explicit-reward", action="store_true", help="every number row must carry reward_se"); a = ap.parse_args()
O = C.HERE + a.tag + "/"; os.makedirs(O, exist_ok=True); MERGED = a.merged.rstrip("/") if a.merged else O + "merged"
import hashlib
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
if a.merged:                                   # audit 2026-12-12, T6: the start model must be the one the run says it is
    mf = json.load(open(MERGED + "/merge_manifest.json")); assert mf["adapter_sha256"] == sha(a.sft + "/adapter_model.safetensors"), "merged start model does not match --sft"
    assert not os.path.exists(O + "run_config.json"), "this tag already has a run: choose a new tag"
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
def log(*x): print(time.strftime("%H:%M:%S"), *x, flush=True)
if not os.path.exists(MERGED + "/config.json"):
    from peft import PeftModel
    m = AutoModelForCausalLM.from_pretrained(C.M7, dtype=torch.bfloat16, device_map={"": 0}); m = PeftModel.from_pretrained(m, a.sft).merge_and_unload(); m.save_pretrained(MERGED, safe_serialization=True)
    AutoTokenizer.from_pretrained(C.M7).save_pretrained(MERGED); del m; torch.cuda.empty_cache(); log("merged", a.sft, "->", MERGED)
tok = AutoTokenizer.from_pretrained(MERGED); tok.padding_side = "left"
rows = json.load(open(C.HERE + a.data)); train = [dict(prompt=r["messages"][:2], meta=json.dumps(C.meta_of(r, explicit=a.explicit_reward))) for r in rows]; random.Random(a.seed).shuffle(train); log("RL questions", len(train), {f: sum(r["form"] == f for r in rows) for f in ("num", "list")})
from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer
from transformers import TrainerCallback
def text_of(c): return c[0]["content"] if isinstance(c, list) else str(c)
STAT = dict(n=0, bad=0, num=0.0, nn=0, lst=0.0, nl=0)
def reward(completions, meta, **kw):
    out = []
    for c, mj in zip(completions, meta):
        mt = json.loads(mj); r = C.reward(text_of(c), mt); out.append(r); STAT["n"] += 1; STAT["bad"] += r < 0
        if r >= 0: STAT["num" if mt["form"] == "num" else "lst"] += r; STAT["nn" if mt["form"] == "num" else "nl"] += 1
    return out
class JsonLog(TrainerCallback):
    def __init__(self, path): self.f = open(path, "a")
    def on_log(self, args, state, control, logs=None, **kw):
        if logs:
            extra = dict(sample_unparsable=STAT["bad"] / max(1, STAT["n"]), sample_num_score=STAT["num"] / max(1, STAT["nn"]), sample_list_score=STAT["lst"] / max(1, STAT["nl"]))
            for k in STAT: STAT[k] = 0 if isinstance(STAT[k], int) else 0.0
            self.f.write(json.dumps(dict(step=state.global_step, time=time.time(), **extra, **{k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in logs.items()})) + "\n"); self.f.flush()
spg = max(1, a.groups * 8 // a.bs)
cfg = dict(output_dir=O, learning_rate=a.lr, per_device_train_batch_size=a.bs, gradient_accumulation_steps=spg, steps_per_generation=spg, num_generations=8, max_completion_length=12, temperature=a.temperature, beta=a.beta,
           bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=1, save_steps=50, save_total_limit=4, max_steps=a.steps, report_to="none",
           remove_unused_columns=False, log_completions=False, warmup_steps=10, lr_scheduler_type="constant_with_warmup", seed=a.seed, dataloader_num_workers=0, disable_dropout=True)
cfg = {k: v for k, v in cfg.items() if k in set(inspect.signature(GRPOConfig.__init__).parameters)}
peft = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
json.dump(dict(vars(a), n_train=len(train), merged=MERGED, tolerance=C.TOL, config={k: str(v) for k, v in cfg.items()}, data_sha256=sha(C.HERE + a.data), script_sha256=sha(os.path.abspath(__file__)), gcommon_sha256=sha(C.HERE + "gcommon.py"), sft_adapter_sha256=sha(a.sft + "/adapter_model.safetensors"),
               lora=dict(r=32, lora_alpha=64, lora_dropout=0.0, new_adapter_on_merged_start=True), rows_with_reward_se=sum("reward_se" in r for r in rows)), open(O + "run_config.json", "w"), indent=1); log("GRPO (graded reward) on", len(train), "questions;", a.groups, "questions x 8 replies per step")
tr = GRPOTrainer(model=MERGED, reward_funcs=[reward], args=GRPOConfig(**cfg), train_dataset=Dataset.from_list(train), processing_class=tok, peft_config=peft, callbacks=[JsonLog(O + "trainer_log.jsonl")])
tr.train(); tr.save_model(O + "adapter"); log("saved", O + "adapter")
