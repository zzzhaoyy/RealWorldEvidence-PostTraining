#!/usr/bin/env python3
"""Two interventions on WHAT RELATION TO THE TRAINING SET lets an unseen entity gain (2026-12-17). Real pool answers only, no answer is changed.
XA  template steering (one-entity questions). A 'pair fact' = family + two targets; for a training entity either the first target (alphabetical, side A) or the second
    (side B) is the stronger one. STEER = pairs on which training entities stand on both sides. Arm TA takes, on every such pair, only answers of entities on side A;
    arm TB only answers of entities on side B; the same number per pair and question type in both arms (min of the two sides, at most CAP). Every other answer of the
    600 (the background) is THE SAME in both arms of a seed and never touches a steerable pair.
XB  level range (two-entity questions). LEVEL of a training condition = mean, over the families C2D, C2B, B2C it has cells in, of the percentile of its mean |effect|
    among the training conditions. LO = the 30 training conditions with the lowest level, HI = the 30 highest, MX = 15 of each (smallest hash per seed).
    In every type whose entities are conditions an arm takes answers whose entities all lie in its set; types about drugs or variants get the SAME draw in all arms;
    the number of answers per type is the same in all arms of a seed (equal quotas cut to what every arm can supply, refilled as in g80_depth_run.py).
600 answers, 400 steps from the base model (batch 32, lr 1e-4). Seeds 40 to 43 for XA, 40 to 42 for XB (what fits into the GPU allocation that ends 2026-12-18 04:56). Scored on xp/suite_xa.json / xp/suite_xb.json (validation and test entities, none in the pool).
Usage: python xp/xp40_run.py --arm TA --seed 40 [--dry]      python xp/xp40_run.py --build-suites"""
import json, os, sys, argparse, subprocess, hashlib, collections, random, importlib.util, numpy as np
ENV0 = dict(os.environ); HX = os.path.dirname(os.path.abspath(__file__)) + "/"; H = os.path.dirname(HX[:-1]) + "/"; PY = sys.executable
sp = importlib.util.spec_from_file_location("g80", H + "g80_depth_run.py"); g = importlib.util.module_from_spec(sp); sp.loader.exec_module(g)
sys.path.insert(0, HX); import xp_common as X
N, STEPS, CAP, SEEDS = 600, 400, 3, dict(xa=(40, 41, 42, 43), xb=(40, 41, 42)); ARMS = {"TA": "xa", "TB": "xa", "LO": "xb", "HI": "xb", "MX": "xb"}; POOL, TYPES, BYT, ENT, T2 = g.POOL, g.TYPES, g.BYT, g.ENT, g.T2
hsh = g.hsh
def fact(x):
    """(family, sorted target pair), the stronger target (None when the answer is 'no clear difference')"""
    op, pol, fam = x["meta"]["type"].split("|"); o = X.opts(x); k = (fam, tuple(sorted(o)))
    if x["gold"] == 2: return k, None
    w = o[x["gold"]]; return k, (w if pol == "str" else o[1 - x["gold"]])
ROW = [i for i, x in enumerate(POOL) if x["meta"]["type"].startswith("row|")]; FACT = {i: fact(POOL[i]) for i in ROW}; SIDE = collections.defaultdict(lambda: collections.defaultdict(list))
for i in ROW:
    k, s = FACT[i]
    if s is not None: SIDE[k][s].append(i)
STEER = sorted(k for k, v in SIDE.items() if len(v) == 2); STEERSET = set(STEER)
def xa_select(arm, seed):
    steer, per = [], collections.Counter()
    for k in STEER:
        a, b = k[1]
        for t in sorted({POOL[i]["meta"]["type"] for s in (a, b) for i in SIDE[k][s]}):
            ca = sorted((i for i in SIDE[k][a] if POOL[i]["meta"]["type"] == t), key=lambda i: hsh(f"xa|{seed}|{POOL[i]['id']}")); cb = sorted((i for i in SIDE[k][b] if POOL[i]["meta"]["type"] == t), key=lambda i: hsh(f"xa|{seed}|{POOL[i]['id']}"))
            m = min(len(ca), len(cb), CAP); steer += (ca if arm == "TA" else cb)[:m]; per[t] += m
    Q = g.quotas(seed); free = {t: [i for i in BYT[t] if not (i in FACT and FACT[i][0] in STEERSET)] for t in TYPES}
    for t in TYPES: random.Random(hsh(f"xabg|{seed}|{t}")).shuffle(free[t])
    b = collections.Counter({t: min(max(0, Q[t] - per[t]), len(free[t])) for t in TYPES}); rng = random.Random(hsh(f"xafill|{seed}"))
    while sum(b.values()) + len(steer) < N:
        lo = min(b[t] + per[t] for t in TYPES if b[t] < len(free[t])); c = [t for t in TYPES if b[t] + per[t] == lo and b[t] < len(free[t])]; b[c[rng.randrange(len(c))]] += 1
    while sum(b.values()) + len(steer) > N:
        hi = max(b[t] for t in TYPES); c = [t for t in TYPES if b[t] == hi]; b[c[rng.randrange(len(c))]] -= 1
    bg = [i for t in TYPES for i in free[t][:b[t]]]; ix = steer + bg; assert len(ix) == N == len(set(ix))
    return ix, dict(steer_answers=len(steer), steer_pairs=len(STEER), background=len(bg), per_type={t: dict(steer=per[t], background=b[t]) for t in TYPES}, background_ids_hash=hashlib.blake2b("|".join(sorted(POOL[i]["id"] for i in bg)).encode(), digest_size=8).hexdigest())
# ---- XB
FAMS = ("C2D", "C2B", "B2C"); cellm = {p: {f: float(np.mean([abs(c["d"]) for c in v["cands"] if c["fam"] == f])) for f in FAMS if any(c["fam"] == f for c in v["cands"])} for p, v in T2.items() if v["kind"] == "cond"}
TRC = sorted(g.POOLC); REF = {f: sorted(cellm[p][f] for p in TRC if f in cellm[p]) for f in FAMS}
def level(p):
    """mean over families of the share of training conditions with a smaller mean |effect| (0 to 1); defined for any condition, read against the training conditions"""
    v = [float(np.searchsorted(REF[f], cellm[p][f], side="left")) / len(REF[f]) for f in FAMS if f in cellm.get(p, {})]; return float(np.mean(v)) if v else None
LEV = {p: level(p) for p in TRC}; ORD = sorted(TRC, key=lambda p: (LEV[p], p)); LOW, HIGH = set(ORD[:30]), set(ORD[30:]); CUT = (LEV[ORD[29]] + LEV[ORD[30]]) / 2
def xb_set(arm, seed):
    if arm == "LO": return set(LOW)
    if arm == "HI": return set(HIGH)
    return set(sorted(LOW, key=lambda p: hsh(f"xb|{seed}|{p}"))[:15]) | set(sorted(HIGH, key=lambda p: hsh(f"xb|{seed}|{p}"))[:15])
def xb_select(arm, seed):
    Q = g.quotas(seed); CT = [t for t in TYPES if g.COND_TYPE[t]]; D = {a: xb_set(a, seed) for a in ("LO", "HI", "MX")}
    av = {t: min(sum(all(e in D[a] for e in ENT[i]) for i in BYT[t]) for a in D) for t in CT}; c = collections.Counter({t: (min(Q[t], av[t]) if t in av else Q[t]) for t in TYPES}); rng = random.Random(hsh(f"xbrefill|{seed}")); need = sum(Q[t] for t in CT)
    assert sum(av.values()) >= need, (seed, sum(av.values()), need)
    while sum(c[t] for t in CT) < need:
        lo = min(c[t] for t in CT if c[t] < av[t]); cand = [t for t in CT if c[t] == lo and c[t] < av[t]]; c[cand[rng.randrange(len(cand))]] += 1
    chosen, info = [], {}
    for t in TYPES:
        ix = list(BYT[t]); random.Random(hsh(f"uni|{seed}|{t}")).shuffle(ix); pick = (ix if not g.COND_TYPE[t] else [i for i in ix if all(e in D[arm] for e in ENT[i])])[:c[t]]
        assert len(pick) == c[t], (t, len(pick), c[t]); info[t] = dict(n=len(pick), equal_quota=Q[t]); chosen += pick
    assert len(chosen) == N == len(set(chosen)); return chosen, dict(conditions=sorted(D[arm]), per_type=info, cut=CUT)
def build_suites():
    C, T = X.load_suite("suite_gconf.json"), X.load_suite("suite_gtest.json"); pick = lambda L, tag, n: sorted(L, key=lambda x: hsh(f"{tag}|{x['id']}"))[:n]
    onst = lambda x: x["meta"]["type"].startswith("row|") and fact(x)[0] in STEERSET
    xa = [x for x in C + T if onst(x)] + pick([x for x in C if x["meta"]["type"].startswith("row|") and not onst(x)], "xa_row", 800) + pick([x for x in C if x["meta"]["type"].startswith("col|")], "xa_col", 800)
    cf = lambda x: x["meta"]["type"].split("|")[0] == "col" and x["meta"]["type"].split("|")[2] in FAMS
    xb = [x for x in C if cf(x) or x["meta"]["type"].split("|")[0] in ("sgn", "con")] + [x for x in T if cf(x) or x["meta"]["type"].startswith("sgn|")]
    for n, S in (("suite_xa.json", xa), ("suite_xb.json", xb)):
        assert len({x["id"] for x in S}) == len(S); f = HX + n
        if os.path.exists(f): assert [x["id"] for x in json.load(open(f))] == [x["id"] for x in S], "existing suite differs"
        else: json.dump(S, open(f, "w"))
        print(n, len(S), dict(collections.Counter((x["id"].split("|")[0], x["meta"]["type"].split("|")[0]) for x in S)))
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", choices=list(ARMS)); ap.add_argument("--seed", type=int); ap.add_argument("--dry", action="store_true"); ap.add_argument("--build-suites", action="store_true"); a = ap.parse_args()
    if a.build_suites: build_suites(); sys.exit(0)
    exp = ARMS[a.arm]; assert a.seed in SEEDS[exp]; TAG = f"{exp}_{a.arm}_s{a.seed}"; ix, info = (xa_select if exp == "xa" else xb_select)(a.arm, a.seed)
    rows = [dict(id=POOL[i]["id"], cohort="ukb", type=POOL[i]["meta"]["type"], family=POOL[i]["meta"]["family"], gold=POOL[i]["gold"], source_split="train",
                 messages=POOL[i]["messages"][:2] + [{"role": "assistant", "content": "ABC"[POOL[i]["gold"]]}]) for i in ix]
    ops = collections.Counter(POOL[i]["meta"]["type"].split("|")[0] for i in ix); print(TAG, len(rows), "answers | per operator", dict(ops), "| gold", dict(collections.Counter(r["gold"] for r in rows)), "|", {k: v for k, v in info.items() if k not in ("per_type", "conditions")}, flush=True)
    if exp == "xb": print("   conditions:", len(info["conditions"]), "| level range", round(min(LEV[p] for p in info["conditions"]), 2), "to", round(max(LEV[p] for p in info["conditions"]), 2), "| two-entity answers", sum(1 for i in ix if POOL[i]["meta"]["type"].startswith("col|") and g.COND_TYPE[POOL[i]["meta"]["type"]]), "of which 'no clear difference'", sum(1 for i in ix if POOL[i]["meta"]["type"].startswith("col|") and g.COND_TYPE[POOL[i]["meta"]["type"]] and POOL[i]["gold"] == 2))
    if a.dry: sys.exit(0)
    f = H + f"train/{TAG}.json"; out = H + f"runs/{TAG}"
    if not os.path.exists(f): json.dump(rows, open(f, "w")); json.dump(dict(tag=TAG, arm=a.arm, seed=a.seed, n=N, steps=STEPS, ids=[POOL[i]["id"] for i in ix], **info), open(H + f"out/{TAG}_sel.json", "w"), indent=1)
    else: assert [(x["id"], x["gold"]) for x in json.load(open(f))] == [(x["id"], x["gold"]) for x in rows], "existing training file differs"
    def run(cmd): print("+", " ".join(cmd), flush=True); subprocess.run(cmd, check=True, env=ENV0)
    run([PY, g.TR, "--stage", "sft", "--data", f, "--out", out, "--model", g.M7, "--seed", str(a.seed), "--batch-size", "32", "--gradient-accumulation", "1", "--lr", "1e-4", "--epochs", "6", "--max-steps", str(STEPS)])
    run([PY, H + "d10_eval.py", "--name", f"{TAG}_ev", "--adapter", out + "/adapter", "--suite", HX + f"suite_{exp}.json", "--bs", "48"])
