#!/usr/bin/env python3
"""Reference line for the acquisition experiments (NOT an arm, NOT pre-registered, written 2026-12-12 after both pre-registrations):
the same base model trained on EVERY answer of the pool (14,439 questions) with the paper's supervised recipe
(batch 32, lr 1e-4, two epochs), scored on the confirmatory test with the same evaluator.
It gives the denominator of an efficiency statement (share of the full-pool gain reached with n released answers).
Outputs train/gr_FULL.json, runs/gr_FULL_s<seed>, out/gr_FULL_s<seed>_test.json. Its scores are read only after the grids are complete."""
import json, os, sys, argparse, subprocess, math
ENV0 = dict(os.environ)
H = os.path.dirname(os.path.abspath(__file__)) + "/"; PY = sys.executable; TR = H + "../cpt_focus_v1/why_cpt/train_ablation.py"; M7 = "/path/to/scratch/models/Qwen2.5-7B-Instruct"
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
assert a.seed in (2, 3, 4)
POOL = json.load(open(H + "suite_gpool.json"))
rows = [dict(id=x["id"], cohort="ukb", type=x["meta"]["type"], family=x["meta"]["family"], gold=x["gold"], source_split="train",
             messages=x["messages"][:2] + [{"role": "assistant", "content": "ABC"[x["gold"]]}]) for x in POOL]
steps = math.ceil(2 * len(rows) / 32); TAG = f"gr_FULL_s{a.seed}"; f = H + "train/gr_FULL.json"; out = H + f"runs/{TAG}"
print(TAG, len(rows), "rows", steps, "steps", flush=True)
if a.dry: sys.exit(0)
if not os.path.exists(f): json.dump(rows, open(f, "w"))
else: assert [x["id"] for x in json.load(open(f))] == [x["id"] for x in rows]
def run(cmd): print("+", " ".join(cmd), flush=True); subprocess.run(cmd, check=True, env=ENV0)
run([PY, TR, "--stage", "sft", "--data", f, "--out", out, "--model", M7, "--seed", str(a.seed), "--batch-size", "32", "--gradient-accumulation", "1", "--lr", "1e-4", "--epochs", "6", "--max-steps", str(steps)])
run([PY, H + "d10_eval.py", "--name", f"{TAG}_test", "--adapter", out + "/adapter", "--suite", H + "suite_gconf.json", "--bs", "48"])
