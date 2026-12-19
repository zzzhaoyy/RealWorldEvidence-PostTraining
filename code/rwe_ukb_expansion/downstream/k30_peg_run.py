#!/usr/bin/env python3
"""Runs of the PEG experiment (2026-12-15); algorithm in k20_peg_core.py, trainer in k31_train.py, plan in out/k_peg_prereg.json.
  --phase probe --seed S --half h   probe model: 3,600 written questions (equal shares) inside half h of the training entities, hard answers, 300 steps; it then answers up to
                                    16 directional questions of every pattern inside the OTHER half -> out/kp_s<S>_h<h>.json
  --phase arm --arm X --seed S      one training set and one model, evaluated on validation entities (_conf) and test entities (_dev) -> out/k_<X>_s<S>_{conf,dev}.json
Arms, 3,600 questions and 450 steps, seeds 40 to 44. POOLh and GENh need no probe; the two training targets of one seed see exactly the same questions.
  POOLh  equal per type from the existing pool, hard answers (current practice)
  GENh   written from the table with equal shares, hard          GENe   the same questions, evidence target
  PEGh   written where the probes are perplexed, hard            PEGe   the same questions, evidence target (the full algorithm)
  PERM   PEGe with the targets permuted among the questions of a type (label control), seeds 40 and 41
Full size, 14,439 questions and 903 steps, seeds 40 to 42
  FPOOL  the whole pool, hard                                     FPEG   the full algorithm, also writing pairs the answer rule leaves undecided
Usage (inside a queue lane): python k30_peg_run.py --phase arm --arm PEGe --seed 40 [--dry]"""
import argparse, collections, json, os, subprocess, sys, time
ENV0 = dict(os.environ)
H = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, H); PY = sys.executable
import numpy as np, k20_peg_core as K
S5 = (40, 41, 42, 43, 44); ARMS = dict(POOLh=(3600, 450, S5), GENh=(3600, 450, S5), GENe=(3600, 450, S5), PEGh=(3600, 450, S5), PEGe=(3600, 450, S5), PERM=(3600, 450, S5[:2]), FPOOL=(14439, 903, S5[:3]), FPEG=(14439, 903, S5[:3])); NPROBE = (3600, 300)
def probe_sets(U, seed, half):
    """(training rows of the probe model, probe questions on the other half)"""
    side = K.halves(seed); inside = lambda h: (lambda x: all(side[e] == h for e in x["meta"]["ents"])); ix = K.select(NPROBE[0], K.seed_int("probe", seed, half), K.patterns(U, inside(half)))
    Zo = K.patterns(U, lambda x: inside(1 - half)(x) and x["gold"] != 2); rng = np.random.default_rng(K.seed_int("probes", seed, half)); P = set()
    for z in sorted(Zo): v = np.array(Zo[z]); rng.shuffle(v); P |= set(v[:K.PROBES].tolist())
    assert not {e for i in ix for e in U[i]["meta"]["ents"]} & {e for i in P for e in U[i]["meta"]["ents"]}; return ix, sorted(P)
def perplexity(U, seed, Z):
    """u(z) from both probe models of a seed"""
    n = {}; I = {x["id"]: i for i, x in enumerate(U)}
    for h in (0, 1): it = json.load(open(H + f"train/kp_s{seed}_h{h}_probes.json")); n.update({I[i]: v for i, v in K.direction_nll(f"kp_s{seed}_h{h}", it).items()})
    return K.signal(Z, [x["meta"]["type"] for x in U], n), len(n)
def training_set(arm, seed):
    n, steps, seeds = ARMS[arm]; assert seed in seeds; info = {}
    if arm == "FPOOL": U = K.universe(); ix = [i for i, x in enumerate(U) if x["meta"].get("pool")]; return K.rows(U, ix), info
    U = K.universe(open_=arm == "FPEG")
    if arm == "POOLh":   # equal per type, at random inside a type
        Z = {(t, ""): ix for t, ix in ((t, [i for i, x in enumerate(U) if x["meta"].get("pool") and x["meta"]["type"] == t]) for t in K.TYPES)}; return K.rows(U, K.select(n, seed, Z)), info
    Z = K.patterns(U); u = None
    if arm[:3] in ("PEG", "FPE", "PER"): u, np_ = perplexity(U, seed, Z); v = sorted(u.items(), key=lambda t: -t[1]); info = dict(probes=np_, perplexity_quartiles=[round(float(q), 3) for q in np.percentile(list(u.values()), [5, 25, 50, 75, 95])], most_perplexing=[[*z, round(q, 2)] for z, q in v[:12]], least_perplexing=[[*z, round(q, 2)] for z, q in v[-6:]])
    R = K.rows(U, K.select(n, seed, Z, u))
    if arm == "PERM":
        rng = np.random.default_rng(K.seed_int("perm", seed)); G = collections.defaultdict(list)
        for i, r in enumerate(R): G[r["type"]].append(i)
        src = [(r["gold"], r["q3"], r["qd"]) for r in R]; keep = 0
        for t in sorted(G):
            for i, j in zip(G[t], rng.permutation(G[t])): R[i]["gold"], R[i]["q3"], R[i]["qd"] = src[j]; keep += src[j][0] == src[i][0]
        info["answers_unchanged_pct"] = round(100 * keep / len(R), 1)
    return R, info
def put(path, obj):
    """write once; a repeated run must reproduce the file"""
    if os.path.exists(path): assert json.load(open(path)) == json.loads(json.dumps(obj)), path + " differs"
    else: json.dump(obj, open(path, "w"))
def run(cmd): print("+", " ".join(cmd), flush=True); subprocess.run(cmd, check=True, env=ENV0)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--phase", choices=["probe", "arm"], required=True); ap.add_argument("--arm", choices=list(ARMS)); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--half", type=int, choices=[0, 1]); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    if a.phase == "probe":
        assert a.seed in S5 and a.half is not None; U = K.universe(); ix, P = probe_sets(U, a.seed, a.half); T = f"kp_s{a.seed}_h{a.half}"; print(json.dumps(dict(tag=T, train=len(ix), probes=len(P), patterns_probed=len({(U[i]["meta"]["type"], l) for i in P for l in U[i]["meta"]["labels"]}))), flush=True)
        if a.dry: raise SystemExit
        put(H + f"train/{T}.json", K.rows(U, ix)); put(H + f"train/{T}_probes.json", [U[i] for i in P])
        run([PY, H + "k31_train.py", "--data", H + f"train/{T}.json", "--out", H + f"runs/{T}", "--loss", "hard", "--steps", str(NPROBE[1]), "--seed", str(a.seed)]); run([PY, H + "d10_eval.py", "--name", T, "--adapter", H + f"runs/{T}/adapter", "--suite", H + f"train/{T}_probes.json", "--bs", "96"]); raise SystemExit
    n, steps, _ = ARMS[a.arm]; T = f"k_{a.arm}_s{a.seed}"
    if a.arm in ("PEGh", "PEGe", "PERM", "FPEG") and not a.dry:
        for _ in range(360):
            if all(os.path.exists(H + f"out/kp_s{a.seed}_h{h}.json") for h in (0, 1)): break
            time.sleep(30)
    R, info = training_set(a.arm, a.seed); assert len(R) == n; c = collections.Counter(r["type"] for r in R); loss = "evidence" if a.arm in ("GENe", "PEGe", "PERM", "FPEG") else "hard"
    info = dict(tag=T, n=n, steps=steps, loss=loss, types=len(c), smallest_type=min(c.values()), largest_type=max(c.values()), gold=dict(collections.Counter(str(r["gold"]) for r in R)), **info); print(json.dumps(info), flush=True)
    if a.dry: raise SystemExit
    put(H + f"train/{T}.json", R); json.dump(info, open(H + f"out/{T}_sel.json", "w"), indent=1)
    run([PY, H + "k31_train.py", "--data", H + f"train/{T}.json", "--out", H + f"runs/{T}", "--loss", loss, "--steps", str(steps), "--seed", str(a.seed)])
    for u, f in (("conf", "suite_gconf.json"), ("dev", "suite_gtest.json")): run([PY, H + "d10_eval.py", "--name", f"{T}_{u}", "--adapter", H + f"runs/{T}/adapter", "--suite", H + f, "--bs", "96"])
