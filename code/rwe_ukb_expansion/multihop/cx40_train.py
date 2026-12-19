#!/usr/bin/env python3
"""Context post-training, first test (2026-12-18): does training on context questions about TRAINING entities give the right context-dependent answers for
entities that were never trained?
Training set: every lettered question of multihop/suite_cx_train.json (59 training entities; one group of people named in each question, answers from the
two held-out regions of UK Biobank). No pool question is added, so the run isolates what the context questions teach.
Arms   CT  the verified answers
       CP  label control (project rule 2026-12-06): the same questions, the answers permuted among the questions of the same task, so the share of every letter
           per task is unchanged and the link between a question and its answer is destroyed
300 steps from the base Qwen2.5-7B, batch 32, lr 1e-4 (the trainer and settings of xp/xp40_run.py). The system prompt is the one of drugbench/db_eval.py,
which scores every run on the held-out entities: multihop/suite_cx.json -> drugbench/out/cx_<arm><seed>.json, and suite_px.json when it exists.
Usage: python cx40_train.py --arm CT --seed 50 [--dry]"""
import argparse, collections, json, os, random, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)) + "/"; B = os.path.dirname(H.rstrip("/")) + "/"; PY = sys.executable; ENV0 = dict(os.environ)
TR = B + "cpt_focus_v1/why_cpt/train_ablation.py"; M7 = "/path/to/scratch/models/Qwen2.5-7B-Instruct"; STEPS = 300; SEEDS = (50, 51, 52)
SYS = "You are an expert in drug discovery, clinical pharmacology and clinical trials."
ap = argparse.ArgumentParser(); ap.add_argument("--arm", choices=["CT", "CP"], required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
assert a.seed in SEEDS; TAG = f"xc_{a.arm}_s{a.seed}"; NAME = f"{a.arm.lower()}{a.seed}"
T = [x for x in json.load(open(H + "suite_cx_train.json")) if x["mode"] == "letter"]; assert all(x["meta"]["bank"] == "train" and x["meta"]["split"] == "train" for x in T)
HELD = json.load(open(H + "suite_cx.json")); assert not ({x["meta"]["start"] for x in T} & {x["meta"]["start"] for x in HELD}) and not ({x["meta"]["cluster"] for x in T} & {x["meta"]["cluster"] for x in HELD})
gold = {x["id"]: x["gold"] for x in T}
if a.arm == "CP":
    by = collections.defaultdict(list)
    for x in T: by[x["task"]].append(x["id"])
    for t, ids in sorted(by.items()):
        ids = sorted(ids); g = [gold[i] for i in ids]; random.Random(f"cp|{a.seed}|{t}").shuffle(g)
        for i, v in zip(ids, g): gold[i] = v
rows = [dict(id=x["id"], cohort="ukb", type=x["meta"]["type"], family=x["meta"]["fam"], gold=gold[x["id"]], source_split="train",
             messages=[{"role": "system", "content": SYS}, {"role": "user", "content": x["user"]}, {"role": "assistant", "content": "ABC"[gold[x["id"]]]}]) for x in T]
print(TAG, len(rows), "answers | per task", dict(collections.Counter(x["task"] for x in T)), "| entities", len({x["meta"]["start"] for x in T}), "| answers equal to the verified ones", sum(gold[x["id"]] == x["gold"] for x in T), flush=True)
if a.dry: sys.exit(0)
os.makedirs(H + "train", exist_ok=True); os.makedirs(H + "runs", exist_ok=True); f = H + f"train/{TAG}.json"; out = H + f"runs/{TAG}"
if not os.path.exists(f): json.dump(rows, open(f, "w"))
else: assert [(x["id"], x["gold"]) for x in json.load(open(f))] == [(x["id"], x["gold"]) for x in rows], "existing training file differs"
def run(cmd): print("+", " ".join(cmd), flush=True); subprocess.run(cmd, check=True, env=ENV0)
if not os.path.exists(out + "/adapter/adapter_config.json"):
    run([PY, TR, "--stage", "sft", "--data", f, "--out", out, "--model", M7, "--seed", str(a.seed), "--batch-size", "32", "--gradient-accumulation", "1", "--lr", "1e-4", "--epochs", "6", "--max-steps", str(STEPS)])
run([PY, B + "drugbench/db_eval.py", "--suite", H + "suite_cx.json", "--name", f"cx_{NAME}", "--adapter", out + "/adapter"])
if os.path.exists(H + "suite_px.json"): run([PY, B + "drugbench/db_eval.py", "--suite", H + "suite_px.json", "--name", f"px_{NAME}", "--adapter", out + "/adapter"])
print(TAG, "done", flush=True)
