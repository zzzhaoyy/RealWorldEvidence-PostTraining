#!/usr/bin/env python3
"""Replication of the second half of PEG, WHAT TO LEARN, on entities that were never a test set (2026-12-16; plan in out/l_swap_prereg.json).
The roles of the entities are exchanged. Training questions are written from the released effects of the 75 former validation and test entities (out/l_closure.json), and the
93 former training entities become the unseen ones, tested on the existing question pool (suite_gpool.json). No entity cluster occurs on both sides.
Every seed writes ONE question set (3,600 questions, equal over types and over the patterns of a type: the shares of arm GEN); its three models differ only in the target:
  H  hard      the answer letter by the rule (ordinary supervised fine-tuning)
  E  evidence  the belief of the evidence, q over three answers and q_dir over two directions (k20_peg_core.py)
  C  control   the letter of H plus the direction term of E, but the direction term only where the letter itself names a direction. C minus H is the extra weight on directions,
               E minus C is the information that a hard label discards, namely the direction of the pairs answered 'no clear difference'.
Found in the dry run before the plan was written: on pairs that the answer rule decides, the belief over the three answers is almost certain (mean of the largest share 0.99), so
the two targets differ almost only in the direction term.
450 steps, batch 32, trainer k31_train.py, seeds 60 to 64.
Usage (inside a queue lane): python l20_swap_run.py --arm E --seed 60 [--dry]"""
import argparse, collections, json, os, subprocess, sys
ENV0 = dict(os.environ)
H = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, H); PY = sys.executable
import k20_peg_core as K
SEEDS = (60, 61, 62, 63, 64); ARMS = ("H", "E", "C"); N, STEPS = 3600, 450; FAM = {"C2D", "C2B", "B2C", "R2B", "G2B", "G2D", "G2C"}
def old_train(t): return any(p + t in K.T2 and K.T2[p + t]["split"] == "train" for p in ("C_", "G_", "R_"))
def universe():
    C = json.load(open(H + "out/l_closure.json")); U = []
    for op, fam, fixed, a, b, g, d, s in C["q"]:
        if K.seed_int("order", op, fam, fixed, a, b) % 2: a, b, g, d = b, a, {0: 1, 1: 0}.get(g, g), -d
        for pol in ("str", "wk"):
            if f"{op}|{pol}|{fam}" in K.TYPES: U.append(K.write(op, pol, fam, fixed, a, b, g, d, s, C["margin"][fam]))
    for f in ("suite_gconf.json", "suite_gtest.json"):          # effect modification and single effect: the verified answers, as in k20 (no contrast with a standard error)
        for x in json.load(open(H + f)):
            t = x["meta"]["type"]; op = t.split("|")[0]
            if op not in ("con", "sgn") or t not in K.TYPES: continue
            tk = x["id"].split("|"); i = [k for k, z in enumerate(tk) if z in FAM][-1]; target = tk[i + 1]; pid = x["meta"]["pid"]; assert tk[i - 1] == pid, x["id"]
            if old_train(target): continue
            g = x["gold"]; U.append(dict(id="sw|" + x["id"], set="kgen", messages=x["messages"][:2], n_opt=3, gold=g, swap=True, core=True, meta=dict(type=t, family=x["meta"]["family"], pid=pid, ents=[pid],
                labels=[x["meta"]["mod"] if op == "con" else target], q3=[float(k == g) for k in range(3)], qd=None if g == 2 else 1.0 - g)))
    assert len({x["id"] for x in U}) == len(U) and all(K.T2[e]["split"] != "train" for x in U for e in x["meta"]["ents"]) and all(x["messages"][0]["content"] == K.SYS for x in U); return U
def training_set(arm, seed):
    U = universe(); R = K.rows(U, K.select(N, seed, K.patterns(U)))
    if arm == "C":
        for r in R: r["qd"] = r["qd"] if r["gold"] != 2 else None
    return R
def put(path, obj):
    if os.path.exists(path): assert json.load(open(path)) == json.loads(json.dumps(obj)), path + " differs"
    else: json.dump(obj, open(path, "w"))
def run(cmd): print("+", " ".join(cmd), flush=True); subprocess.run(cmd, check=True, env=ENV0)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--arm", choices=ARMS, required=True); ap.add_argument("--seed", type=int, choices=SEEDS, required=True); ap.add_argument("--dry", action="store_true"); a = ap.parse_args(); T = f"l_{a.arm}_s{a.seed}"
    R = training_set(a.arm, a.seed); assert len(R) == N; c = collections.Counter(r["type"] for r in R); loss = "hard" if a.arm == "H" else "evidence"
    test = {e for x in json.load(open(H + "suite_gpool.json")) for e in x["id"].split("|") if e in K.T2}; assert not {K.CL[e] for e in test} & {K.CL[e] for r in R for e in r["id"].split("|") if e in K.T2}, "cluster on both sides"
    info = dict(tag=T, n=N, steps=STEPS, loss=loss, types=len(c), smallest_type=min(c.values()), largest_type=max(c.values()), gold=dict(collections.Counter(str(r["gold"]) for r in R)), with_direction=sum(r["qd"] is not None for r in R),
                mean_top_belief=round(sum(max(r["q3"]) for r in R) / N, 3), mean_direction_belief=round(sum(max(r["qd"], 1 - r["qd"]) for r in R if r["qd"] is not None) / sum(r["qd"] is not None for r in R), 3)); print(json.dumps(info), flush=True)
    if a.dry: raise SystemExit
    put(H + f"train/{T}.json", R); json.dump(info, open(H + f"out/{T}_sel.json", "w"), indent=1)
    run([PY, H + "k31_train.py", "--data", H + f"train/{T}.json", "--out", H + f"runs/{T}", "--loss", loss, "--steps", str(STEPS), "--seed", str(a.seed)])
    run([PY, H + "d10_eval.py", "--name", T, "--adapter", H + f"runs/{T}/adapter", "--suite", H + "suite_gpool.json", "--bs", "96"])
