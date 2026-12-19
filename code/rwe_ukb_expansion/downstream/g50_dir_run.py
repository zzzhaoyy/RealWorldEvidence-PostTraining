#!/usr/bin/env python3
"""Map-guided, direction-steered acquisition (2026-12-13/14). Request 2026-12-13: test which training data give a gain on which answers, then design a
training whose direction can be chosen (hierarchical).
Level 1 (across question types): the same number of answers for every type, in EVERY arm (two pre-registered grids found no rule better than this).
Level 2 (inside a type): which answers. The development analysis g40_exposure.py (development runs, test entities) estimated what a released answer lifts on
questions about unseen entities: answers of the same type that share the TRANSFER UNIT of the question (row: the target pair and its targets | con: the
modifier and the target | sgn: the target | col: the target, effect near zero). The coefficients (log2 fit of out/g_exposure.json) are frozen in MAP below.
Arms (300 answers, one training of 300 steps from the base model, the recipe of round 1 of g20_loop.py):
    BAL      uniform draw inside a type (reference)
    COV      greedy maximisation of the transfer predicted by MAP over ALL units of the type (the general direction)
    DIR      the same greedy rule, for a chosen DIRECTION: a set of targets. Directions are rule-defined halves of the target names:
             half(t, split) = blake2b('dir|split|t') mod 2 -> A / B, for three independent splits. Reference set and candidates = pool questions of the type
             whose targets all lie in the half; when a type runs out of them, the rest is drawn uniformly from the type (counted in the selection file).
    PERM     label control of DIR: the same questions, answers permuted among the selected questions of the same type.
The predicted transfer of a selection S to a reference question q of the same type is sum_k beta_k * log2(1 + count_k(q, S)), counts as in g40_exposure.py.
The validation suite is not read for selection. Usage: python g50_dir_run.py --arm DIR --split 1 --half A --seed 5 [--dry] | --predict"""
import json, os, sys, argparse, subprocess, hashlib, collections, math, random
import numpy as np
ENV0 = dict(os.environ)
H = os.path.dirname(os.path.abspath(__file__)) + "/"; PY = sys.executable; TR = H + "../cpt_focus_v1/why_cpt/train_ablation.py"; M7 = "/path/to/scratch/models/Qwen2.5-7B-Instruct"
N, STEPS, SEEDS, SPLITS, NHALF = 300, 300, (5, 6, 7), (1, 2, 3), 2
MAP = dict(row=dict(pair=3.40, tgt=2.60), col=dict(tgt=0.02), con=dict(mod=10.13, tgt=2.35), sgn=dict(tgt=8.88))     # out/g_exposure.json, log2 fit, same-type units
FAM = {"C2D", "C2B", "B2C", "R2B", "G2B", "G2D", "G2C"}
def hsh(s): return int(hashlib.blake2b(s.encode(), digest_size=6).hexdigest(), 16)
def sig(id_, typ):
    """transfer unit of a question: row (a, b) sorted | col (t,) | sgn (t,) | con (t, modifier)"""
    tk = id_.split("|"); i = [k for k, t in enumerate(tk) if t in FAM][-1]; op = typ.split("|")[0]; rest = tk[i + 1:]
    return tuple(sorted(rest)) if op == "row" else ((rest[0], rest[1]) if op == "con" else (rest[0],))
def targets(op, s): return s if op == "row" else s[:1]
def half(t, split): return "AB"[hsh(f"dir|{split}|{t}") % NHALF]
def in_dir(op, s, split, h): return all(half(t, split) == h for t in targets(op, s))
def pred(op, q, cnt_sig, cnt_t, cnt_m):
    """predicted transfer (points) to a question with unit q from the selected answers of its type"""
    B = MAP[op]
    if op == "row": p = cnt_sig[q]; return B["pair"] * math.log2(1 + p) + B["tgt"] * math.log2(1 + cnt_t[q[0]] + cnt_t[q[1]] - 2 * p)
    if op == "con": return B["mod"] * math.log2(1 + cnt_m[q[1]]) + B["tgt"] * math.log2(1 + cnt_t[q[0]])
    return B["tgt"] * math.log2(1 + cnt_t[q[0]])
def counts(op, sigs):
    cs, ct, cm = collections.Counter(sigs), collections.Counter(), collections.Counter()
    for s in sigs:
        for t in targets(op, s): ct[t] += 1
        if op == "con": cm[s[1]] += 1
    return cs, ct, cm
def greedy(op, ref, cand, k, rng):
    """ref: Counter unit -> number of reference questions | cand: dict unit -> list of pool indices (shuffled) | k answers. Returns pool indices."""
    out, sel = [], []; tot = sum(ref.values()); cand = {s: list(v) for s, v in cand.items() if v}
    while len(out) < k and cand:
        cs, ct, cm = counts(op, sel); base = {q: pred(op, q, cs, ct, cm) for q in ref}; best, bs = -1.0, []
        for s in sorted(cand):
            cs2, ct2, cm2 = counts(op, sel + [s]); g = sum(n * (pred(op, q, cs2, ct2, cm2) - base[q]) for q, n in ref.items()) / tot
            if g > best + 1e-12: best, bs = g, [s]
            elif abs(g - best) <= 1e-12: bs.append(s)
        s = bs[rng.randrange(len(bs))]; out.append(cand[s].pop()); sel.append(s)
        if not cand[s]: del cand[s]
    return out
POOL = json.load(open(H + "suite_gpool.json")); TYPES = json.load(open(H + "out/g_types.json"))["types"]
BYT = collections.defaultdict(list)
for i, x in enumerate(POOL): BYT[x["meta"]["type"]].append(i)
SIG = [sig(x["id"], x["meta"]["type"]) for x in POOL]
def quotas(seed):
    """the allocation of g20_loop.py's BAL arm: every type the same number, the remainder to random types; depends on the seed only"""
    rng = random.Random(hsh(f"quota|{seed}")); q = collections.Counter(); n = 0
    while n < N:
        lo = min(q[t] for t in TYPES if q[t] < len(BYT[t])); c = [t for t in TYPES if q[t] == lo and q[t] < len(BYT[t])]; q[c[rng.randrange(len(c))]] += 1; n += 1
    return q
def select(arm, seed, split=None, h=None):
    Q = quotas(seed); chosen, info = [], {}
    for t in TYPES:
        op = t.split("|")[0]; rng = random.Random(hsh(f"sel|{'DIR' if arm == 'PERM' else arm}|{split}|{h}|{seed}|{t}")); ix = list(BYT[t]); rng.shuffle(ix)
        if arm == "BAL": pick = ix[:Q[t]]; fill = 0
        else:
            inside = ix if arm == "COV" else [i for i in ix if in_dir(op, SIG[i], split, h)]
            ref = collections.Counter(SIG[i] for i in inside); cand = collections.defaultdict(list)
            for i in inside: cand[SIG[i]].append(i)
            pick = greedy(op, ref, cand, Q[t], rng) if inside else []; fill = Q[t] - len(pick)
            if fill: rest = [i for i in ix if i not in set(pick)]; pick += rest[:fill]
        chosen += pick; info[t] = dict(n=len(pick), units=len({SIG[i] for i in pick}), filled_from_outside=fill)
    assert len(chosen) == N == len(set(chosen)); return chosen, info
def rows_of(ix, arm, seed, split, h):
    gold = {i: POOL[i]["gold"] for i in ix}
    if arm == "PERM":
        rng = random.Random(hsh(f"perm|{split}|{h}|{seed}")); G = collections.defaultdict(list)
        for i in ix: G[POOL[i]["meta"]["type"]].append(i)
        for t, v in sorted(G.items()):
            g = [gold[i] for i in v]; rng.shuffle(g)
            for i, x in zip(v, g): gold[i] = x
    return [dict(id=POOL[i]["id"], cohort="ukb", type=POOL[i]["meta"]["type"], family=POOL[i]["meta"]["family"], gold=gold[i], source_split="train",
                 messages=POOL[i]["messages"][:2] + [{"role": "assistant", "content": "ABC"[gold[i]]}]) for i in ix]
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", choices=["BAL", "COV", "DIR", "PERM"]); ap.add_argument("--split", type=int); ap.add_argument("--half", choices=["A", "B"])
    ap.add_argument("--seed", type=int); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    assert a.seed in SEEDS and ((a.arm in ("DIR", "PERM")) == (a.split in SPLITS and a.half in ("A", "B"))) and (a.arm in ("DIR", "PERM") or (a.split is None and a.half is None))
    TAG = f"gd_{a.arm}{a.split or ''}{a.half or ''}_s{a.seed}"; ix, info = select(a.arm, a.seed, a.split, a.half); rows = rows_of(ix, a.arm, a.seed, a.split, a.half)
    print(TAG, len(rows), "answers |", sum(v["filled_from_outside"] for v in info.values()), "filled from outside the direction | units per type", {t: v["units"] for t, v in info.items()}, flush=True)
    if a.dry: sys.exit(0)
    f = H + f"train/{TAG}.json"; out = H + f"runs/{TAG}"
    if not os.path.exists(f): json.dump(rows, open(f, "w")); json.dump(dict(tag=TAG, arm=a.arm, split=a.split, half=a.half, seed=a.seed, ids=[POOL[i]["id"] for i in ix], per_type=info), open(H + f"out/{TAG}_sel.json", "w"), indent=1)
    else: assert [(x["id"], x["gold"]) for x in json.load(open(f))] == [(x["id"], x["gold"]) for x in rows], "existing training file differs"
    def run(cmd): print("+", " ".join(cmd), flush=True); subprocess.run(cmd, check=True, env=ENV0)
    run([PY, TR, "--stage", "sft", "--data", f, "--out", out, "--model", M7, "--seed", str(a.seed), "--batch-size", "32", "--gradient-accumulation", "1", "--lr", "1e-4", "--epochs", "6", "--max-steps", str(STEPS)])
    run([PY, H + "d10_eval.py", "--name", f"{TAG}_test", "--adapter", out + "/adapter", "--suite", H + "suite_gconf.json", "--bs", "48"])
