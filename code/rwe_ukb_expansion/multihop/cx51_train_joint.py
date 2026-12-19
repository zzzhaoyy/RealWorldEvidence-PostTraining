#!/usr/bin/env python3
"""Joint evidence post-training: the broad pool AND the paired group questions in one model (written 2026-12-18 21:50, registered in out/xj_prereg.json before any run).
Why: on entities never trained, the model trained on the broad pool alone (gv_V14439_s20, no group questions) has 73.3 pair accuracy where the group does not
change the answer (Sonnet 72.4) but 6.1 where it does, and the model trained on the group questions alone (M1T) has 60.5 and 34.1. Neither is ahead of Sonnet
at the cohort's own mix of pairs (2.67% flip pairs). Does one model trained on both keep both abilities?
Arms   JT   every question of the pool (downstream/suite_gpool.json, 14,439 verified answers, the training set of gv_V14439) plus the M1 group questions
            (suite_cx_train.json + suite_cx_stable_train.json, 2,208 verified answers) entered three times: 21,063 rows, 1,316 steps at batch 32 = 2.0 passes.
            The pool gets its 2 passes as in gv_V14439 and each group question 6 (M1T alone: 6.5).
       JP   label control (project rule 2026-12-06): the same rows, the answers of the group questions permuted among the questions of the same task with the
            permutation of M1P of the same seed. The pool answers stay verified.
       ST   sequential: the finished pool adapter gv_V14439_s20 / s21 / s22 (for seeds 50 / 51 / 52) is trained further on the M1 group questions, 450 steps (as M1T).
       SP   label control of ST: permuted group answers.
       REFV / REFP   no training: the finished pool adapters gv_V14439_s20..24 (verified answers) and gv_P14439_s20..22 (permuted answers) answer the two banks.
Trainer and settings of cx41_train_mixed.py / h10_scale_run.py (batch 32, lr 1e-4, base Qwen2.5-7B). Refuses to run outside a SLURM job, so every run ends with the job.
Every trained run answers suite_cx.json (cx_), suite_cx_stable.json (cs_) with drugbench/db_eval.py and the confirmatory test of the pool (downstream/suite_gconf.json)
with downstream/d10_eval.py, to see what the group questions cost on the questions that name no group.
Usage: python cx51_train_joint.py --arm JT --seed 50 [--dry]"""
import argparse, collections, hashlib, json, os, random, re, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)) + "/"; B = os.path.dirname(H.rstrip("/")) + "/"; D = B + "downstream/"; PY = sys.executable; ENV0 = dict(os.environ)
TR = B + "cpt_focus_v1/why_cpt/train_ablation.py"; M7 = "/path/to/scratch/models/Qwen2.5-7B-Instruct"
SEEDS = dict(JT=(50, 51, 52), JP=(50, 51, 52), ST=(50, 51, 52), SP=(50, 51, 52), REFV=(20, 21, 22, 23, 24), REFP=(20, 21, 22)); COPIES = 3; STEPS = dict(J=1316, S=450); POOLSEED = {50: 20, 51: 21, 52: 22}
SYS = "You are an expert in drug discovery, clinical pharmacology and clinical trials."
ap = argparse.ArgumentParser(); ap.add_argument("--arm", choices=list(SEEDS), required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
assert a.seed in SEEDS[a.arm]; TAG = f"xj_{a.arm}_s{a.seed}"; NAME = f"{a.arm.lower()}{a.seed}"
def run(cmd): print("+", " ".join(cmd), flush=True); subprocess.run(cmd, check=True, env=ENV0)
def answer(adapter, conf):
    for pre, suite in (("cx", "suite_cx.json"), ("cs", "suite_cx_stable.json")): run([PY, B + "drugbench/db_eval.py", "--suite", H + suite, "--name", f"{pre}_{NAME}", "--adapter", adapter])
    if conf: run([PY, D + "d10_eval.py", "--name", f"{TAG}_conf", "--adapter", adapter, "--suite", D + "suite_gconf.json", "--bs", "48"])
if a.arm.startswith("REF"):
    ad = D + f"runs/gv_{'V' if a.arm == 'REFV' else 'P'}14439_s{a.seed}/adapter"; assert os.path.exists(ad + "/adapter_config.json"), ad
    print(TAG, "answers of", ad, flush=True)
    if a.dry: sys.exit(0)
    assert os.environ.get("SLURM_JOB_ID"), "run inside a SLURM job"
    answer(ad, False); print(TAG, "done", flush=True); sys.exit(0)
def load(f): return [x for x in json.load(open(H + f)) if x["mode"] == "letter"]
G = load("suite_cx_train.json") + load("suite_cx_stable_train.json"); POOL = json.load(open(D + "suite_gpool.json"))
assert len({x["id"] for x in G}) == len(G) == 2208 and all(x["meta"]["bank"] == "train" and x["meta"]["split"] == "train" for x in G) and len(POOL) == 14439
HELD = [x for f in ("suite_cx.json", "suite_cx_stable.json") for x in json.load(open(H + f))]; strip = lambda s: re.sub(r"^[A-Z]_", "", s)
hs = {x["meta"]["start"] for x in HELD}; hc = {x["meta"]["cluster"] for x in HELD}
assert not ({x["meta"]["start"] for x in G} & hs) and not ({x["meta"]["cluster"] for x in G} & hc)
ptok = {t for x in POOL for t in [x["meta"]["pid"]] + x["meta"]["src"].split("|")[2:]}                    # every entity a pool question is about (one or two per question)
assert not ({strip(t) for t in ptok if re.match(r"^[A-Z]_", t)} & hs) and not (ptok & hc), "a pool question is about a held-out entity"
named = collections.Counter(h for x in POOL for h in hs if re.search(r"(?<![a-z0-9_])" + re.escape(h) + r"(?![a-z0-9_])", x["messages"][1]["content"]))
gold = {x["id"]: x["gold"] for x in G}
if a.arm.endswith("P"):
    by = collections.defaultdict(list)
    for x in G: by[x["task"]].append(x["id"])
    for t, ids in sorted(by.items()):
        ids = sorted(ids); g = [gold[i] for i in ids]; random.Random(f"xe|{a.seed}|{t}").shuffle(g)        # the permutation of cx41_train_mixed.py (M1P of the same seed)
        for i, v in zip(ids, g): gold[i] = v
grow = lambda x, k: dict(id=x["id"] + ("" if k == 0 else f"#{k + 1}"), cohort="ukb", type=x["meta"]["type"], family=x["meta"]["fam"], gold=gold[x["id"]], source_split="train",
                         messages=[{"role": "system", "content": SYS}, {"role": "user", "content": x["user"]}, {"role": "assistant", "content": "ABC"[gold[x["id"]]]}])
if a.arm[0] == "J":
    rows = [dict(id=x["id"], cohort="ukb", type=x["meta"]["type"], family=x["meta"]["family"], gold=x["gold"], source_split="train", messages=x["messages"][:2] + [{"role": "assistant", "content": "ABC"[x["gold"]]}]) for x in POOL]
    rows += [grow(x, k) for k in range(COPIES) for x in G]; steps = STEPS["J"]; init = None
else:
    rows = [grow(x, 0) for x in G]; steps = STEPS["S"]; init = D + f"runs/gv_V14439_s{POOLSEED[a.seed]}/adapter"; assert os.path.exists(init + "/adapter_config.json"), init
assert len({r["id"] for r in rows}) == len(rows)
print(TAG, len(rows), "rows | steps", steps, "| passes", round(steps * 32 / len(rows), 2), "| group questions", len(G), "x", COPIES if a.arm[0] == "J" else 1, "| group answers equal to the verified ones", sum(gold[x["id"]] == x["gold"] for x in G),
      "| start from", init or "the base model", "| held-out entity names that occur in pool question text (as a group, never as the entity)", dict(named), flush=True)
if a.dry: sys.exit(0)
assert os.environ.get("SLURM_JOB_ID"), "run inside a SLURM job"
os.makedirs(H + "train", exist_ok=True); os.makedirs(H + "runs", exist_ok=True); f = H + f"train/{TAG}.json"; out = H + f"runs/{TAG}"
if not os.path.exists(f): json.dump(rows, open(f, "w"))
else: assert [(x["id"], x["gold"]) for x in json.load(open(f))] == [(x["id"], x["gold"]) for x in rows], "existing training file differs"
if not os.path.exists(out + "/adapter/adapter_config.json"):
    run([PY, TR, "--stage", "sft", "--data", f, "--out", out, "--model", M7, "--seed", str(a.seed), "--batch-size", "32", "--gradient-accumulation", "1", "--lr", "1e-4", "--epochs", "8", "--max-steps", str(steps)] + (["--init", init] if init else []))
answer(out + "/adapter", True); print(TAG, "done", flush=True)
