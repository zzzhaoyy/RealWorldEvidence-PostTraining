#!/usr/bin/env python3
"""Training compute of the runs reported in the post-training paper (2026-12-07): wall-clock training seconds, optimizer steps, training rows and the GPU,
read from each run's own logs (SFT: <run>/log_history.json train_runtime + status.json device / dataset_rows; RL: graded/<run>/trainer_log.jsonl train_runtime
+ run_config.json). Nothing is estimated: a run without a logged runtime is listed with None. -> out/compute.json (read by paper/scripts/pt2_numbers.py).
Usage: python x90_compute.py"""
import json, os
W = "/path/to/workspace/rwe_ukb_expansion_20261130/"; DS = W + "downstream/"
SFT = {"Main SFT, Qwen2.5-7B (seed 0)": W + "runs/no_cpt_sft_seed0/sft", "Main SFT, Qwen2.5-7B (seed 1)": W + "runs/no_cpt_sft_seed1/sft",
       "Main SFT, Qwen2.5-14B": DS + "runs/sft14", "Main SFT, Qwen3-14B": DS + "runs/sft_q3", "All designs, Qwen2.5-7B": DS + "runs/sft_alld",
       "Variety: 450 q, 7 families": DS + "runs/N450", "Variety: 900 q, 7 families": DS + "runs/N900", "Variety: 1,800 q, 7 families": DS + "runs/K7_all",
       "Variety: 3,600 q, 7 families": DS + "runs/N3600", "Variety: 1,800 q, 1 family (C2D)": DS + "runs/K1_C2D",
       "Label control: shuffled": DS + "runs/sft_SHF", "Label control: random": DS + "runs/sft_RND", "Label control: inverted": DS + "runs/sft_INV",
       "Label control: permuted in groups": DS + "runs/sft_WGS", "Matched pair: true (GX)": DS + "runs/sft_GX", "Matched pair: permuted (WGX)": DS + "runs/sft_WGX"}
RL = {"RL on numbers, from the number model (50 steps)": W + "graded/fx_rl_s0", "RL on numbers, from all-designs SFT (50 steps)": W + "graded/fx_alld_rl_s0"}      # 2026-12-12: the redo grid (audit R01 / T1-T3)
SUPM = {"Matched supervised control, from the number model (50 steps)": W + "graded/fx_sup_s0", "Matched supervised control, from all-designs SFT (50 steps)": W + "graded/fx_alld_sup_s0"}
def card(run):      # the card named in the queue log line that started the run (q_y.sh writes it)
    import glob, re
    for f in glob.glob(DS + "queue/*.log"):
        m = re.search(r"start " + re.escape(run) + r" \(.*?(A100|H100)", open(f).read())
        if m: return {"A100": "NVIDIA A100-SXM4-80GB", "H100": "NVIDIA H100 NVL"}[m.group(1)]
    return None
out = {}
for k, d in SFT.items():
    r = dict(kind="sft", seconds=None, steps=None, rows=None, gpu=None)
    if os.path.exists(d + "/log_history.json"):
        L = [x for x in json.load(open(d + "/log_history.json")) if "train_runtime" in x]
        if L: r.update(seconds=L[-1]["train_runtime"], steps=L[-1].get("step"))
    if os.path.exists(d + "/status.json"):
        st = json.load(open(d + "/status.json")); r.update(rows=st.get("configuration", {}).get("dataset_rows"), gpu=st.get("device"))
    out[k] = r
for k, d in RL.items():
    r = dict(kind="rl", seconds=None, steps=None, rows=None, gpu=None)
    if os.path.exists(d + "/trainer_log.jsonl"):
        L = [json.loads(x) for x in open(d + "/trainer_log.jsonl") if "train_runtime" in x]
        if L: r.update(seconds=L[-1]["train_runtime"], steps=L[-1].get("step"))
    if os.path.exists(d + "/run_config.json"):
        c = json.load(open(d + "/run_config.json")); r.update(rows=c.get("n_train"), group=c.get("groups"), batch=c.get("bs"), gpu=card(os.path.basename(d)))
    T = [json.loads(x).get("num_tokens") for x in open(d + "/trainer_log.jsonl")] if os.path.exists(d + "/trainer_log.jsonl") else []; r.update(tokens=max([t for t in T if t] or [None]))
    out[k] = r
for k, d in SUPM.items():
    r = dict(kind="sup", seconds=None, steps=None, rows=None, gpu=card(os.path.basename(d)))
    L = json.load(open(d + "/log_history.json")); t = [x for x in L if "train_runtime" in x]; r.update(seconds=t[-1]["train_runtime"], steps=t[-1].get("step"), tokens=max(x.get("num_tokens") or 0 for x in L))
    c = json.load(open(d + "/run_config.json")); r.update(rows=c.get("n_train"), group=c.get("questions_per_step")); out[k] = r
json.dump(out, open(DS + "out/compute.json", "w"), indent=1)
for k, r in out.items(): print(f"{k:50s} {r['kind']:4s} {r['seconds']} s, {r['steps']} steps, {r['rows']} rows, {r['gpu']}")
