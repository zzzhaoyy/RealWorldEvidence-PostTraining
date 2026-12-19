#!/usr/bin/env python3
"""Context post-training, second test (written 2026-12-18 03:20, not yet run): can a model learn WHEN the group of people changes the answer?
Why: the first test (cx40_train.py, flip pairs only) reached 48.6 flip pair accuracy on unseen entities, but an entity-blind group rule learnt from the
same training questions reaches 45.2 (cx22_rule_ref.py). Flip pairs alone cannot separate 'learnt a rule about the group' from 'knows what this entity
does in this group', and a model trained on flips only may change its answer everywhere. This run trains on flip AND stable pairs and is scored on both.
Arms   M1T  single-attribute questions: every lettered question of suite_cx_train.json plus every question of suite_cx_stable_train.json, verified answers
       M1P  label control (project rule 2026-12-06): the same questions, answers permuted among the questions of the same task
       M2T  M1T plus two-attribute profile questions: NPROF flip pairs and NPROF stable pairs of suite_px_train.json / suite_px_stable_train.json (fixed hash order)
       M2P  label control of M2T
Steps: about 6.5 passes over the training set at batch 32 (M1 450 steps, M2 900 steps), lr 1e-4, from the base Qwen2.5-7B (trainer of xp/xp40_run.py).
Every run is scored on the held-out entities with drugbench/db_eval.py: suite_cx.json (cx_), suite_cx_stable.json (cs_), suite_px.json (px_), suite_px_stable.json (ps_).
Usage: python cx41_train_mixed.py --arm M1T --seed 50 [--dry]"""
import argparse, collections, hashlib, json, os, random, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)) + "/"; B = os.path.dirname(H.rstrip("/")) + "/"; PY = sys.executable; ENV0 = dict(os.environ)
TR = B + "cpt_focus_v1/why_cpt/train_ablation.py"; M7 = "/path/to/scratch/models/Qwen2.5-7B-Instruct"; SEEDS = (50, 51, 52); NPROF = 1000; STEPS = dict(M1=450, M2=900)
SYS = "You are an expert in drug discovery, clinical pharmacology and clinical trials."
ap = argparse.ArgumentParser(); ap.add_argument("--arm", choices=["M1T", "M1P", "M2T", "M2P"], required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
assert a.seed in SEEDS; TAG = f"xe_{a.arm}_s{a.seed}"; NAME = f"{a.arm.lower()}{a.seed}"; SET = a.arm[:2]
hsh = lambda s: hashlib.blake2b(s.encode(), digest_size=6).hexdigest()
def load(f): return [x for x in json.load(open(H + f)) if x["mode"] == "letter"]
def first_pairs(L, n):
    keep = set(sorted({x["meta"]["pair"] for x in L}, key=hsh)[:n]); return [x for x in L if x["meta"]["pair"] in keep]
T = load("suite_cx_train.json") + load("suite_cx_stable_train.json")
if SET == "M2": T += first_pairs(load("suite_px_train.json"), NPROF) + first_pairs(load("suite_px_stable_train.json"), NPROF)
assert len({x["id"] for x in T}) == len(T) and all(x["meta"]["bank"] == "train" and x["meta"]["split"] == "train" for x in T)
HELD = [x for f in ("suite_cx.json", "suite_cx_stable.json", "suite_px.json", "suite_px_stable.json") for x in json.load(open(H + f))]
assert not ({x["meta"]["start"] for x in T} & {x["meta"]["start"] for x in HELD}) and not ({x["meta"]["cluster"] for x in T} & {x["meta"]["cluster"] for x in HELD})
gold = {x["id"]: x["gold"] for x in T}
if a.arm.endswith("P"):
    by = collections.defaultdict(list)
    for x in T: by[x["task"]].append(x["id"])
    for t, ids in sorted(by.items()):
        ids = sorted(ids); g = [gold[i] for i in ids]; random.Random(f"xe|{a.seed}|{t}").shuffle(g)
        for i, v in zip(ids, g): gold[i] = v
rows = [dict(id=x["id"], cohort="ukb", type=x["meta"]["type"], family=x["meta"]["fam"], gold=gold[x["id"]], source_split="train",
             messages=[{"role": "system", "content": SYS}, {"role": "user", "content": x["user"]}, {"role": "assistant", "content": "ABC"[gold[x["id"]]]}]) for x in T]
print(TAG, len(rows), "answers | steps", STEPS[SET], "| passes", round(STEPS[SET] * 32 / len(rows), 1), "| per task", dict(collections.Counter(x["task"] for x in T)), "| entities", len({x["meta"]["start"] for x in T}),
      "| answers equal to the verified ones", sum(gold[x["id"]] == x["gold"] for x in T), flush=True)
if a.dry: sys.exit(0)
os.makedirs(H + "train", exist_ok=True); os.makedirs(H + "runs", exist_ok=True); f = H + f"train/{TAG}.json"; out = H + f"runs/{TAG}"
if not os.path.exists(f): json.dump(rows, open(f, "w"))
else: assert [(x["id"], x["gold"]) for x in json.load(open(f))] == [(x["id"], x["gold"]) for x in rows], "existing training file differs"
def run(cmd): print("+", " ".join(cmd), flush=True); subprocess.run(cmd, check=True, env=ENV0)
if not os.path.exists(out + "/adapter/adapter_config.json"):
    run([PY, TR, "--stage", "sft", "--data", f, "--out", out, "--model", M7, "--seed", str(a.seed), "--batch-size", "32", "--gradient-accumulation", "1", "--lr", "1e-4", "--epochs", "8", "--max-steps", str(STEPS[SET])])
for pre, suite in (("cx", "suite_cx.json"), ("cs", "suite_cx_stable.json"), ("px", "suite_px.json"), ("ps", "suite_px_stable.json")):
    run([PY, B + "drugbench/db_eval.py", "--suite", H + suite, "--name", f"{pre}_{NAME}", "--adapter", out + "/adapter"])
print(TAG, "done", flush=True)
