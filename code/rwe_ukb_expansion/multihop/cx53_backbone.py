#!/usr/bin/env python3
"""Joint evidence post-training on two other backbones (add-on to out/xj_prereg.json; registered in out/xk_prereg.json before any run of this script).
Same rows, steps and settings as arm JT / JP of cx51_train_joint.py (pool 14,439 verified answers + 2,208 group questions x3, 21,063 rows, 1,316 steps, batch 32,
lr 1e-4), only the base model changes:  q14 = Qwen2.5-14B-Instruct   q3 = Qwen3-14B (answers without thinking, as in training).
Arms  JT    verified answers          JP    group answers permuted inside a task (permutation of seed 50 of cx41 / cx51), pool answers verified
      BASE  no training: the untrained backbone answers the same suites
Every run answers suite_cx.json (cx_), suite_cx_stable.json (cs_) with drugbench/db_eval.py and the confirmatory test of the pool with downstream/d10_eval.py.
Refuses to run outside a SLURM job. Usage: python cx53_backbone.py --backbone q14 --arm JT --seed 50 [--dry]"""
import argparse, collections, json, os, random, re, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)) + "/"; B = os.path.dirname(H.rstrip("/")) + "/"; D = B + "downstream/"; PY = sys.executable; ENV0 = dict(os.environ)
TR = B + "cpt_focus_v1/why_cpt/train_ablation.py"; MODEL = dict(q14="/path/to/scratch/models/Qwen2.5-14B-Instruct", q3="/path/to/scratch/models/Qwen3-14B"); COPIES = 3; STEPS = 1316
SYS = "You are an expert in drug discovery, clinical pharmacology and clinical trials."
ap = argparse.ArgumentParser(); ap.add_argument("--backbone", choices=list(MODEL), required=True); ap.add_argument("--arm", choices=["JT", "JP", "BASE"], required=True); ap.add_argument("--seed", type=int, default=50); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
assert a.seed == 50; M = MODEL[a.backbone]; assert os.path.isdir(M), M
TAG = f"xk_{a.backbone}_{a.arm}" + ("" if a.arm == "BASE" else f"_s{a.seed}"); NAME = f"{a.arm.lower()}{a.backbone}" + ("" if a.arm == "BASE" else f"s{a.seed}")
def run(cmd): print("+", " ".join(cmd), flush=True); subprocess.run(cmd, check=True, env=ENV0)
def answer(adapter):
    ad = ["--adapter", adapter] if adapter else []
    for pre, suite in (("cx", "suite_cx.json"), ("cs", "suite_cx_stable.json")): run([PY, B + "drugbench/db_eval.py", "--suite", H + suite, "--name", f"{pre}_{NAME}", "--model", M] + ad)
    run([PY, D + "d10_eval.py", "--name", f"{TAG}_conf", "--model", M, "--suite", D + "suite_gconf.json", "--bs", "32"] + ad)
if a.arm == "BASE":
    print(TAG, "answers of the untrained", M, flush=True)
    if a.dry: sys.exit(0)
    assert os.environ.get("SLURM_JOB_ID"), "run inside a SLURM job"
    answer(""); print(TAG, "done", flush=True); sys.exit(0)
def load(f): return [x for x in json.load(open(H + f)) if x["mode"] == "letter"]
G = load("suite_cx_train.json") + load("suite_cx_stable_train.json"); POOL = json.load(open(D + "suite_gpool.json"))
assert len({x["id"] for x in G}) == len(G) == 2208 and all(x["meta"]["bank"] == "train" and x["meta"]["split"] == "train" for x in G) and len(POOL) == 14439
HELD = [x for f in ("suite_cx.json", "suite_cx_stable.json") for x in json.load(open(H + f))]; strip = lambda s: re.sub(r"^[A-Z]_", "", s)
hs = {x["meta"]["start"] for x in HELD}; hc = {x["meta"]["cluster"] for x in HELD}
assert not ({x["meta"]["start"] for x in G} & hs) and not ({x["meta"]["cluster"] for x in G} & hc)
ptok = {t for x in POOL for t in [x["meta"]["pid"]] + x["meta"]["src"].split("|")[2:]}
assert not ({strip(t) for t in ptok if re.match(r"^[A-Z]_", t)} & hs) and not (ptok & hc), "a pool question is about a held-out entity"
gold = {x["id"]: x["gold"] for x in G}
if a.arm == "JP":
    by = collections.defaultdict(list)
    for x in G: by[x["task"]].append(x["id"])
    for t, ids in sorted(by.items()):
        ids = sorted(ids); g = [gold[i] for i in ids]; random.Random(f"xe|{a.seed}|{t}").shuffle(g)
        for i, v in zip(ids, g): gold[i] = v
grow = lambda x, k: dict(id=x["id"] + ("" if k == 0 else f"#{k + 1}"), cohort="ukb", type=x["meta"]["type"], family=x["meta"]["fam"], gold=gold[x["id"]], source_split="train",
                         messages=[{"role": "system", "content": SYS}, {"role": "user", "content": x["user"]}, {"role": "assistant", "content": "ABC"[gold[x["id"]]]}])
rows = [dict(id=x["id"], cohort="ukb", type=x["meta"]["type"], family=x["meta"]["family"], gold=x["gold"], source_split="train", messages=x["messages"][:2] + [{"role": "assistant", "content": "ABC"[x["gold"]]}]) for x in POOL]
rows += [grow(x, k) for k in range(COPIES) for x in G]; assert len({r["id"] for r in rows}) == len(rows) == 21063
ref = H + f"train/xj_{a.arm}_s{a.seed}.json"                                              # the training file of the 7B run of the same arm and seed: the rows must be identical
if os.path.exists(ref): assert [(x["id"], x["gold"]) for x in json.load(open(ref))] == [(x["id"], x["gold"]) for x in rows], "rows differ from the 7B run"
print(TAG, len(rows), "rows | steps", STEPS, "| model", M, "| group answers equal to the verified ones", sum(gold[x["id"]] == x["gold"] for x in G), "| same rows as the 7B run", os.path.exists(ref), flush=True)
if a.dry: sys.exit(0)
assert os.environ.get("SLURM_JOB_ID"), "run inside a SLURM job"
os.makedirs(H + "train", exist_ok=True); os.makedirs(H + "runs", exist_ok=True); f = H + f"train/{TAG}.json"; out = H + f"runs/{TAG}"
if not os.path.exists(f): json.dump(rows, open(f, "w"))
else: assert [(x["id"], x["gold"]) for x in json.load(open(f))] == [(x["id"], x["gold"]) for x in rows], "existing training file differs"
if not os.path.exists(out + "/adapter/adapter_config.json"):
    run([PY, TR, "--stage", "sft", "--data", f, "--out", out, "--model", M, "--seed", str(a.seed), "--batch-size", "32", "--gradient-accumulation", "1", "--lr", "1e-4", "--epochs", "8", "--max-steps", str(STEPS)])
answer(out + "/adapter"); print(TAG, "done", flush=True)
