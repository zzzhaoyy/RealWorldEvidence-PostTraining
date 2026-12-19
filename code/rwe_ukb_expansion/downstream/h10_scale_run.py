#!/usr/bin/env python3
"""Scaling with the number of distinct cohort answers, at fixed training compute (2026-12-15).
Until now the budget curve stopped at 1,200 answers (300 steps) and its upper reference used all 14,439 answers with 903 steps, so volume and compute were mixed.
Here EVERY run trains the base model for the same 903 steps (batch 32, lr 1e-4); only the number of distinct answers changes.
  V450 V900 V1800 V3600 V7200   nested random subsets of the pool with the pool's own composition by question type
  V14439                        the whole pool (a seed changes only the order of training)
  P14439                        label control: the whole pool, answers permuted among the questions of the same type
Subsets: inside a type the questions are shuffled by seed and get the position (rank + 0.5) / size of the type; the subset of size n is the n smallest positions over
the whole pool. It is nested by construction and keeps the mix of types. Training entities only.
Scored on the confirmatory test (validation entities) and on the development test (test entities) with the frozen evaluator.
Usage: python h10_scale_run.py --arm V900 --seed 20 [--dry]"""
import json, os, sys, argparse, subprocess, hashlib, collections, random
ENV0 = dict(os.environ)
H = os.path.dirname(os.path.abspath(__file__)) + "/"; PY = sys.executable; TR = H + "../cpt_focus_v1/why_cpt/train_ablation.py"; M7 = "/path/to/scratch/models/Qwen2.5-7B-Instruct"
STEPS = 903; SIZES = (450, 900, 1800, 3600, 7200, 14439)
SEEDS = {**{f"V{n}": (20, 21, 22, 23, 24) for n in SIZES}, "P14439": (20, 21, 22)}
def hsh(s): return int(hashlib.blake2b(s.encode(), digest_size=6).hexdigest(), 16)
POOL = json.load(open(H + "suite_gpool.json")); BYT = collections.defaultdict(list)
for i, x in enumerate(POOL): BYT[x["meta"]["type"]].append(i)
assert len(POOL) == SIZES[-1]
def select(n, seed):
    pos = []
    for t in sorted(BYT):
        ix = list(BYT[t]); random.Random(hsh(f"scale|{seed}|{t}")).shuffle(ix); pos += [((r + 0.5) / len(ix), hsh(f"tie|{seed}|{i}"), i) for r, i in enumerate(ix)]
    return [i for _, _, i in sorted(pos)[:n]]
def golds(arm, seed, ix):
    g = {i: POOL[i]["gold"] for i in ix}
    if arm[0] == "P":
        for t in sorted(BYT): v = [g[i] for i in BYT[t]]; random.Random(hsh(f"perm|{seed}|{t}")).shuffle(v); g.update(zip(BYT[t], v))
    return g
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", choices=list(SEEDS), required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--dry", action="store_true"); a = ap.parse_args(); assert a.seed in SEEDS[a.arm]
    n = int(a.arm[1:]); TAG = f"gv_{a.arm}_s{a.seed}"; ix = select(n, a.seed); G = golds(a.arm, a.seed, ix); assert len(set(ix)) == n
    rows = [dict(id=POOL[i]["id"], cohort="ukb", type=POOL[i]["meta"]["type"], family=POOL[i]["meta"]["family"], gold=G[i], source_split="train",
                 messages=POOL[i]["messages"][:2] + [{"role": "assistant", "content": "ABC"[G[i]]}]) for i in ix]
    c = collections.Counter(r["type"] for r in rows); info = dict(tag=TAG, arm=a.arm, seed=a.seed, n=n, steps=STEPS, epochs=round(STEPS * 32 / n, 1), types=len(c), smallest_type=min(c.values()), largest_type=max(c.values()),
                gold=dict(collections.Counter(r["gold"] for r in rows)), answers_changed=sum(G[i] != POOL[i]["gold"] for i in ix))
    print(json.dumps(info), flush=True)
    if a.dry: sys.exit(0)
    f = H + f"train/{TAG}.json"; out = H + f"runs/{TAG}"
    if not os.path.exists(f): json.dump(rows, open(f, "w")); json.dump(dict(info, ids=[r["id"] for r in rows]), open(H + f"out/{TAG}_sel.json", "w"))
    else: assert [(x["id"], x["gold"]) for x in json.load(open(f))] == [(x["id"], x["gold"]) for x in rows], "existing training file differs"
    def run(cmd): print("+", " ".join(cmd), flush=True); subprocess.run(cmd, check=True, env=ENV0)
    run([PY, TR, "--stage", "sft", "--data", f, "--out", out, "--model", M7, "--seed", str(a.seed), "--batch-size", "32", "--gradient-accumulation", "1", "--lr", "1e-4", "--epochs", "6", "--max-steps", str(STEPS)])
    for name, suite in ((f"{TAG}_conf", "suite_gconf.json"), (f"{TAG}_dev", "suite_gtest.json")): run([PY, H + "d10_eval.py", "--name", name, "--adapter", out + "/adapter", "--suite", H + suite, "--bs", "48"])
