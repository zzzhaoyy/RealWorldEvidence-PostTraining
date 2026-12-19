#!/usr/bin/env python3
"""Replication of an unplanned result: at a fixed number of answers, is evidence about a MIDDLE number of training diseases better than evidence spread
over all of them? (2026-12-14)
The pre-registered disease-diversity grid ge_* (g70_div_run.py, out/g_div_report.json) did not support its primary (all diseases minus 8 diseases on
two-disease questions +2.81 [-4.83, 10.05]). Unplanned: the middle arm (24 diseases) was the highest in all five seeds, +5.32 [-0.98, 11.4] over all
diseases on two-disease questions, +2.36 [0.1, 4.73] on one-disease questions, +2.18 [-1.71, 5.14] on the macro over 23 types (g73_div_extra.py, written
after the report was read). In that grid a disease was named in a median of 7 to 9 answers when all diseases were used, 19 to 23 with 24 diseases, 36 to 76
with 8. This experiment makes 24 diseases against all diseases the primary comparison, with new seeds and new disease draws.
    D(k, seed)  = the k training conditions with the smallest blake2b('div2|seed|X'); nested, D(12) inside D(24) inside D(40).
    K12, K24, K40, ALL (every training condition). In every type whose entities are conditions an arm takes answers whose entities all lie in its D.
    Types about drugs or variants get the SAME uniform draw in every arm.
    The number of answers per type is THE SAME IN ALL ARMS of a seed: the equal quotas, except that a condition type in which the twelve diseases of K12 do
    not offer enough answers is cut to what they offer, and the shortfall goes, one answer at a time, to the condition type with the fewest answers that
    still has spare ones inside D(12).
    K24 and ALL: seeds 10 to 17 (the primary comparison). K12 and K40: seeds 10 to 13 (shape of the curve).
600 answers, one training of 600 steps from the base model (batch 32, lr 1e-4), scored on the confirmatory test (validation entities).
Usage: python g80_depth_run.py --arm K24 --seed 10 [--dry]"""
import json, os, sys, argparse, subprocess, hashlib, collections, random
ENV0 = dict(os.environ)
H = os.path.dirname(os.path.abspath(__file__)) + "/"; PY = sys.executable; TR = H + "../cpt_focus_v1/why_cpt/train_ablation.py"; M7 = "/path/to/scratch/models/Qwen2.5-7B-Instruct"
N, STEPS, KS = 600, 600, dict(K12=12, K24=24, K40=40, ALL=None)
SEEDS = dict(K24=tuple(range(10, 18)), ALL=tuple(range(10, 18)), K12=(10, 11, 12, 13), K40=(10, 11, 12, 13))
FAM = {"C2D", "C2B", "B2C", "R2B", "G2B", "G2D", "G2C"}
def hsh(s): return int(hashlib.blake2b(s.encode(), digest_size=6).hexdigest(), 16)
T2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json")); kind = {p: v["kind"] for p, v in T2.items()}
TC = sorted(p for p, v in T2.items() if v["split"] == "train" and v["kind"] == "cond")
def ents(id_, typ):
    tk = id_.split("|"); i = [k for k, t in enumerate(tk) if t in FAM][-1]; return tuple(tk[i + 2:]) if typ.startswith("col|") else (tk[i - 1],)
POOL = json.load(open(H + "suite_gpool.json")); TYPES = json.load(open(H + "out/g_types.json"))["types"]; BYT = collections.defaultdict(list)
for i, x in enumerate(POOL): BYT[x["meta"]["type"]].append(i)
ENT = [ents(x["id"], x["meta"]["type"]) for x in POOL]; assert all(e in T2 and T2[e]["split"] == "train" for es in ENT for e in es)
COND_TYPE = {t: all(kind[e] == "cond" for i in BYT[t] for e in ENT[i]) for t in TYPES}; POOLC = sorted({e for t in TYPES if COND_TYPE[t] for i in BYT[t] for e in ENT[i]})
def quotas(seed):                                                  # identical to g60_nbr_run.py
    rng = random.Random(hsh(f"quota600|{seed}")); q = collections.Counter(); n = 0
    while n < N:
        lo = min(q[t] for t in TYPES if q[t] < len(BYT[t])); c = [t for t in TYPES if q[t] == lo and q[t] < len(BYT[t])]; q[c[rng.randrange(len(c))]] += 1; n += 1
    return q
def subset(k, seed): return set(sorted(POOLC, key=lambda x: hsh(f"div2|{seed}|{x}"))[:k]) if k else set(POOLC)
def counts(seed):
    """answers per type, shared by the three arms of a seed"""
    Q = quotas(seed); D = subset(KS["K12"], seed); CT = [t for t in TYPES if COND_TYPE[t]]; av = {t: sum(all(e in D for e in ENT[i]) for i in BYT[t]) for t in CT}
    c = collections.Counter({t: (min(Q[t], av[t]) if t in av else Q[t]) for t in TYPES}); rng = random.Random(hsh(f"refill|{seed}")); need = sum(Q[t] for t in CT)
    assert sum(av.values()) >= need, (seed, sum(av.values()), need)
    while sum(c[t] for t in CT) < need:
        lo = min(c[t] for t in CT if c[t] < av[t]); cand = [t for t in CT if c[t] == lo and c[t] < av[t]]; c[cand[rng.randrange(len(cand))]] += 1
    return c, Q
def select(arm, seed):
    C, Q = counts(seed); D = subset(KS[arm], seed); chosen, info = [], {}
    for t in TYPES:
        ix = list(BYT[t]); random.Random(hsh(f"uni|{seed}|{t}")).shuffle(ix)
        pick = (ix if not COND_TYPE[t] else [i for i in ix if all(e in D for e in ENT[i])])[:C[t]]; info[t] = dict(n=len(pick), equal_quota=Q[t])
        assert len(pick) == C[t], (t, len(pick), C[t]); chosen += pick
    assert len(chosen) == N == len(set(chosen)); return chosen, info, D
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", choices=list(KS)); ap.add_argument("--seed", type=int); ap.add_argument("--dry", action="store_true"); a = ap.parse_args(); assert a.seed in SEEDS[a.arm]
    TAG = f"gf_{a.arm}_s{a.seed}"; ix, info, D = select(a.arm, a.seed)
    rows = [dict(id=POOL[i]["id"], cohort="ukb", type=POOL[i]["meta"]["type"], family=POOL[i]["meta"]["family"], gold=POOL[i]["gold"], source_split="train",
                 messages=POOL[i]["messages"][:2] + [{"role": "assistant", "content": "ABC"[POOL[i]["gold"]]}]) for i in ix]
    cond = [i for i in ix if COND_TYPE[POOL[i]["meta"]["type"]]]; named = {e for i in cond for e in ENT[i]}; ops = collections.Counter(POOL[i]["meta"]["type"].split("|")[0] for i in ix)
    print(TAG, len(rows), "answers | in condition types:", len(cond), "| distinct conditions named:", len(named), "| per operator", dict(ops), "| types moved off the equal quota:", sum(v["n"] != v["equal_quota"] for v in info.values()),
          "| gold", dict(collections.Counter(r["gold"] for r in rows)), "| subset:", (sorted(T2[d]["entity"] for d in D) if KS[a.arm] and KS[a.arm] <= 12 else len(D)), flush=True)
    if a.dry: sys.exit(0)
    f = H + f"train/{TAG}.json"; out = H + f"runs/{TAG}"
    if not os.path.exists(f): json.dump(rows, open(f, "w")); json.dump(dict(tag=TAG, arm=a.arm, k=KS[a.arm], seed=a.seed, subset=sorted(D), ids=[POOL[i]["id"] for i in ix], per_type=info, distinct_conditions_named=len(named)), open(H + f"out/{TAG}_sel.json", "w"), indent=1)
    else: assert [(x["id"], x["gold"]) for x in json.load(open(f))] == [(x["id"], x["gold"]) for x in rows], "existing training file differs"
    def run(cmd): print("+", " ".join(cmd), flush=True); subprocess.run(cmd, check=True, env=ENV0)
    run([PY, TR, "--stage", "sft", "--data", f, "--out", out, "--model", M7, "--seed", str(a.seed), "--batch-size", "32", "--gradient-accumulation", "1", "--lr", "1e-4", "--epochs", "6", "--max-steps", str(STEPS)])
    run([PY, H + "d10_eval.py", "--name", f"{TAG}_test", "--adapter", out + "/adapter", "--suite", H + "suite_gconf.json", "--bs", "48"])
