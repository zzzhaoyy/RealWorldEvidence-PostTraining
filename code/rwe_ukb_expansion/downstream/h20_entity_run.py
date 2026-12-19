#!/usr/bin/env python3
"""Scaling of extrapolation with the number of TRAINING ENTITIES (2026-12-15), at the same fixed 903 steps as h10_scale_run.py.
  E8 E4 E2   one eighth, one quarter, one half of the training diseases, drug classes and genes (stratified by kind, at least two of each), with ALL pool questions
             whose entities lie in the subset. Nested. This is what a cohort programme gets by analysing more entities, so questions and entities grow together.
  M8 M4 M2   matched control of the same seed: the same number of questions of every type, drawn from ALL training entities. Only the breadth of entities differs from E.
The reference with every entity is V14439 of h10_scale_run.py. Scored on validation entities and on test entities, none of which occurs in the pool.
Usage: python h20_entity_run.py --arm E4 --seed 30 [--dry]"""
import json, os, sys, argparse, subprocess, hashlib, collections, random
ENV0 = dict(os.environ)
H = os.path.dirname(os.path.abspath(__file__)) + "/"; PY = sys.executable; TR = H + "../cpt_focus_v1/why_cpt/train_ablation.py"; M7 = "/path/to/scratch/models/Qwen2.5-7B-Instruct"
STEPS = 903; SEEDS = {a: (30, 31, 32, 33, 34) for a in ("E8", "E4", "E2", "M8", "M4", "M2")}; FAM = {"C2D", "C2B", "B2C", "R2B", "G2B", "G2D", "G2C"}
def hsh(s): return int(hashlib.blake2b(s.encode(), digest_size=6).hexdigest(), 16)
POOL = json.load(open(H + "suite_gpool.json")); BYT = collections.defaultdict(list)
for i, x in enumerate(POOL): BYT[x["meta"]["type"]].append(i)
T2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json")); kind = {p: v["kind"] for p, v in T2.items()}
def ents(id_, typ):
    tk = id_.split("|"); i = [k for k, t in enumerate(tk) if t in FAM][-1]; return tuple(q for q in tk[i + 2:] if q in T2) if typ.startswith("col|") else (tk[i - 1],)   # test ids of "weaker" questions end in a tag
ENT = [ents(x["id"], x["meta"]["type"]) for x in POOL]; TRN = sorted({e for es in ENT for e in es}); assert all(T2[e]["split"] == "train" for e in TRN)
def subset(share, seed):
    S = set()
    for k in ("cond", "drug", "gene"): v = sorted((e for e in TRN if kind[e] == k), key=lambda e: hsh(f"ent|{seed}|{e}")); S |= set(v[:max(2, round(len(v) / share))])
    return S
def select(arm, seed):
    S = subset(int(arm[1:]), seed); E = [i for i, es in enumerate(ENT) if all(e in S for e in es)]
    if arm[0] == "E": return E
    c = collections.Counter(POOL[i]["meta"]["type"] for i in E); out = []
    for t in sorted(c): ix = list(BYT[t]); random.Random(hsh(f"match|{seed}|{arm[1:]}|{t}")).shuffle(ix); out += ix[:c[t]]
    return out
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", choices=list(SEEDS), required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--dry", action="store_true"); a = ap.parse_args(); assert a.seed in SEEDS[a.arm]
    TAG = f"gw_{a.arm}_s{a.seed}"; ix = select(a.arm, a.seed); n = len(ix); G = {i: POOL[i]["gold"] for i in ix}; assert len(set(ix)) == n; NE = collections.Counter(kind[e] for e in {e for i in ix for e in ENT[i]})
    rows = [dict(id=POOL[i]["id"], cohort="ukb", type=POOL[i]["meta"]["type"], family=POOL[i]["meta"]["family"], gold=G[i], source_split="train",
                 messages=POOL[i]["messages"][:2] + [{"role": "assistant", "content": "ABC"[G[i]]}]) for i in ix]
    c = collections.Counter(r["type"] for r in rows); info = dict(tag=TAG, arm=a.arm, seed=a.seed, n=n, steps=STEPS, epochs=round(STEPS * 32 / n, 1), types=len(c), smallest_type=min(c.values()), largest_type=max(c.values()),
                gold=dict(collections.Counter(r["gold"] for r in rows)), entities=dict(NE))
    print(json.dumps(info), flush=True)
    if a.dry: sys.exit(0)
    f = H + f"train/{TAG}.json"; out = H + f"runs/{TAG}"
    if not os.path.exists(f): json.dump(rows, open(f, "w")); json.dump(dict(info, ids=[r["id"] for r in rows]), open(H + f"out/{TAG}_sel.json", "w"))
    else: assert [(x["id"], x["gold"]) for x in json.load(open(f))] == [(x["id"], x["gold"]) for x in rows], "existing training file differs"
    def run(cmd): print("+", " ".join(cmd), flush=True); subprocess.run(cmd, check=True, env=ENV0)
    run([PY, TR, "--stage", "sft", "--data", f, "--out", out, "--model", M7, "--seed", str(a.seed), "--batch-size", "32", "--gradient-accumulation", "1", "--lr", "1e-4", "--epochs", "6", "--max-steps", str(STEPS)])
    for name, suite in ((f"{TAG}_conf", "suite_gconf.json"), (f"{TAG}_dev", "suite_gtest.json")): run([PY, H + "d10_eval.py", "--name", name, "--adapter", out + "/adapter", "--suite", H + suite, "--bs", "48"])
