#!/usr/bin/env python3
"""Does evidence about COMORBID diseases carry over to an unseen disease more than evidence about other diseases? (2026-12-14)
Question 2026-12-14: does training on a disease extrapolate to similar diseases, e.g. through comorbidity?
Development evidence (test entities only): g41_entity_exposure.py (a training answer about a comorbid neighbour moves the answer about the unseen disease,
+1.4 points per doubling when it agrees, -1.7 when it disagrees, nothing for placebo neighbours) and g42_neighbour_rule.py (a rule that copies from the five
most comorbid training diseases scores 82.9 on two-entity questions; training gains sit where that rule is right).
This experiment is the intervention: the SAME number of answers, the same question types, only the diseases the evidence is about differ.
    comorbidity(X, Y) = log rate ratio of a new diagnosis of Y in people with X, from the TRAINING condition's own row of the effect table, double-centred.
                        No answer about Y enters. NB(Y) = the 5 most comorbid training conditions.
    direction         = one half of the validation conditions (blake2b('ent|split|Y') mod 2), three independent splits.
    E(split, half)    = training conditions that are neighbours of a disease of this half and of no disease of the other half (exclusive neighbours).
    NEAR(split, half) = in every type whose entities are conditions, answers whose entities all lie in E(split, half); when a type runs out, answers about
                        conditions that are nobody's neighbour, then answers without any entity of the other half's E (both counted in the selection file).
                        Types about drugs or variants get the same uniform draw in every arm.
    BAL               = uniform draw inside every type (reference at the same budget).
600 answers, the same number per type, one training of 600 steps from the base model (batch 32, lr 1e-4), scored on the confirmatory test (validation entities).
Usage: python g60_nbr_run.py --arm NEAR --split 1 --half A --seed 5 [--dry]"""
import json, os, sys, argparse, subprocess, hashlib, collections, random
import numpy as np
ENV0 = dict(os.environ)
H = os.path.dirname(os.path.abspath(__file__)) + "/"; PY = sys.executable; TR = H + "../cpt_focus_v1/why_cpt/train_ablation.py"; M7 = "/path/to/scratch/models/Qwen2.5-7B-Instruct"
N, STEPS, SEEDS, SPLITS, K = 600, 600, (5, 6, 7), (1, 2, 3), 5
FAM = {"C2D", "C2B", "B2C", "R2B", "G2B", "G2D", "G2C"}
def hsh(s): return int(hashlib.blake2b(s.encode(), digest_size=6).hexdigest(), 16)
T2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json")); name = {p: v["entity"] for p, v in T2.items()}; kind = {p: v["kind"] for p, v in T2.items()}
TC = sorted(p for p, v in T2.items() if v["split"] == "train" and v["kind"] == "cond"); ALLC = sorted(p for p in T2 if kind[p] == "cond"); VC = sorted(p for p, v in T2.items() if v["split"] == "val" and v["kind"] == "cond")
cell = {p: {(c["fam"], c["target"]): c["d"] for c in T2[p]["cands"]} for p in TC}
raw = {(x, y): cell[x][("C2D", name[y])] for x in TC for y in ALLC if y != x and ("C2D", name[y]) in cell[x]}
rowm = {x: float(np.mean([v for (a, b), v in raw.items() if a == x])) for x in TC}; _cv = collections.defaultdict(list)
for (a, b), v in sorted(raw.items()): _cv[b].append(v)
colm = {y: float(np.mean(v)) for y, v in _cv.items()}; gm = float(np.mean([raw[k] for k in sorted(raw)]))
def com(x, y): return raw[(x, y)] - rowm[x] - colm[y] + gm if (x, y) in raw else None
def neighbours(y):
    c = sorted([(com(x, y), x) for x in TC if com(x, y) is not None], reverse=True); return frozenset(x for _, x in c[:K]) if len(c) >= 2 * K else None
NB = {y: neighbours(y) for y in VC}; VCN = [y for y in VC if NB[y]]
def half(y, split): return "AB"[hsh(f"ent|{split}|{y}") % 2]
def exclusive(split, h):
    own = set().union(*[NB[y] for y in VCN if half(y, split) == h]); oth = set().union(*[NB[y] for y in VCN if half(y, split) != h]); return own - oth, oth - own, own | oth
def ents(id_, typ):
    tk = id_.split("|"); i = [k for k, t in enumerate(tk) if t in FAM][-1]; return tuple(tk[i + 2:]) if typ.startswith("col|") else (tk[i - 1],)
POOL = json.load(open(H + "suite_gpool.json")); TYPES = json.load(open(H + "out/g_types.json"))["types"]; BYT = collections.defaultdict(list)
for i, x in enumerate(POOL): BYT[x["meta"]["type"]].append(i)
ENT = [ents(x["id"], x["meta"]["type"]) for x in POOL]; assert all(e in T2 and T2[e]["split"] == "train" for es in ENT for e in es)
COND_TYPE = {t: all(kind[e] == "cond" for i in BYT[t] for e in ENT[i]) for t in TYPES}
def quotas(seed):
    rng = random.Random(hsh(f"quota600|{seed}")); q = collections.Counter(); n = 0
    while n < N:
        lo = min(q[t] for t in TYPES if q[t] < len(BYT[t])); c = [t for t in TYPES if q[t] == lo and q[t] < len(BYT[t])]; q[c[rng.randrange(len(c))]] += 1; n += 1
    return q
def select(arm, seed, split=None, h=None):
    Q = quotas(seed); chosen, info = [], {}
    if arm == "NEAR": E_own, E_oth, anyone = exclusive(split, h)
    for t in TYPES:
        if arm == "BAL" or not COND_TYPE[t]:
            ix = list(BYT[t]); random.Random(hsh(f"uni|{seed}|{t}")).shuffle(ix); pick = ix[:Q[t]]; info[t] = dict(n=len(pick), own=None, neutral=None, mixed=None)
        else:
            ix = list(BYT[t]); random.Random(hsh(f"near|{split}|{h}|{seed}|{t}")).shuffle(ix)
            own = [i for i in ix if all(e in E_own for e in ENT[i])]; neu = [i for i in ix if all(e not in anyone for e in ENT[i])]
            mix = [i for i in ix if not any(e in E_oth for e in ENT[i]) and i not in set(own) and i not in set(neu)]
            pick = (own + neu + mix)[:Q[t]]; a = min(len(own), Q[t]); b = min(len(neu), Q[t] - a); info[t] = dict(n=len(pick), own=a, neutral=b, mixed=len(pick) - a - b)
        assert len(pick) == Q[t], (t, len(pick), Q[t]); chosen += pick
    assert len(chosen) == N == len(set(chosen)); return chosen, info
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", choices=["BAL", "NEAR"]); ap.add_argument("--split", type=int); ap.add_argument("--half", choices=["A", "B"])
    ap.add_argument("--seed", type=int); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    assert a.seed in SEEDS and ((a.arm == "NEAR") == (a.split in SPLITS and a.half in ("A", "B"))) and (a.arm == "NEAR" or (a.split is None and a.half is None))
    TAG = f"gn_{a.arm}{a.split or ''}{a.half or ''}_s{a.seed}"; ix, info = select(a.arm, a.seed, a.split, a.half)
    rows = [dict(id=POOL[i]["id"], cohort="ukb", type=POOL[i]["meta"]["type"], family=POOL[i]["meta"]["family"], gold=POOL[i]["gold"], source_split="train",
                 messages=POOL[i]["messages"][:2] + [{"role": "assistant", "content": "ABC"[POOL[i]["gold"]]}]) for i in ix]
    tot = {k: sum(v[k] or 0 for v in info.values()) for k in ("own", "neutral", "mixed")}
    print(TAG, len(rows), "answers | in condition types:", tot, "| exclusive neighbours", (len(exclusive(a.split, a.half)[0]) if a.arm == "NEAR" else None), flush=True)
    if a.dry: sys.exit(0)
    f = H + f"train/{TAG}.json"; out = H + f"runs/{TAG}"
    if not os.path.exists(f): json.dump(rows, open(f, "w")); json.dump(dict(tag=TAG, arm=a.arm, split=a.split, half=a.half, seed=a.seed, ids=[POOL[i]["id"] for i in ix], per_type=info), open(H + f"out/{TAG}_sel.json", "w"), indent=1)
    else: assert [(x["id"], x["gold"]) for x in json.load(open(f))] == [(x["id"], x["gold"]) for x in rows], "existing training file differs"
    def run(cmd): print("+", " ".join(cmd), flush=True); subprocess.run(cmd, check=True, env=ENV0)
    run([PY, TR, "--stage", "sft", "--data", f, "--out", out, "--model", M7, "--seed", str(a.seed), "--batch-size", "32", "--gradient-accumulation", "1", "--lr", "1e-4", "--epochs", "6", "--max-steps", str(STEPS)])
    run([PY, H + "d10_eval.py", "--name", f"{TAG}_test", "--adapter", out + "/adapter", "--suite", H + "suite_gconf.json", "--bs", "48"])
