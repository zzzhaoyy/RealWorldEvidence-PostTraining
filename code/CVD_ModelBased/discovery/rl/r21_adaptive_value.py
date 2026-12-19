#!/usr/bin/env python3
"""RL trial v3, step 2 — is there anything to gain from deciding AFTER seeing results? Model-free policies on the effect profiles (no language model, no data access).

Episode: one entity, its menu of targets, a budget of B queries, one at a time. A query reveals the entity's specificity score in region D (uD) for that target.
Reward of a query = clip(uH^2 - sH^2, -1, 9) in a held-out region (H1 for validation, H2 for test): the squared distance from typical, corrected for noise, so that chance deviations average to zero.
Policies:
  random         B random targets
  static_mean    the B targets with the largest mean reward over training entities (no look at this entity)
  adaptive_ridge after each query, predict the uD of every remaining target from the uD values seen so far (ridge fitted on the training entities), query the largest predicted u^2 + residual variance
  greedy_same    (not a policy) reward if each query's own uD were known in advance: the B largest uD^2 - sD^2  -> what perfect foresight of region D would give
  other_region   (ceiling) the B targets with the largest reward in the OTHER held-out region
Usage: python rl/r21_adaptive_value.py [B=8]"""
import sys, os, json, random, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.dirname(HERE), "out", "rl") + "/"; B = int(sys.argv[1]) if len(sys.argv) > 1 else 8
P = json.load(open(OUT + "profiles.json")); SMAX = float(os.environ.get("SMAX", 1.0))
def rew(u, s): return float(np.clip(u * u - s * s, -1.0, 9.0))
def boot(a, b, cl, n=4000):
    d = np.array(a) - np.array(b); cl = np.array(cl); keys = list(dict.fromkeys(cl)); ix = {c: np.where(cl == c)[0] for c in keys}; rng = np.random.default_rng(7); bs = [d[np.concatenate([ix[keys[i]] for i in rng.integers(0, len(keys), len(keys))])].mean() for _ in range(n)]
    return f"{d.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]"
for kind in ("cond", "gene"):
    ents = {p: x for p, x in P.items() if x["kind"] == kind}; tr = [p for p, x in ents.items() if x["split"] == "train"]
    targets = sorted({(c["fam"], c["target"]) for p in tr for c in ents[p]["cands"]}); tix = {t: i for i, t in enumerate(targets)}
    def vec(p, key):
        v = np.full(len(targets), np.nan)
        for c in ents[p]["cands"]:
            if (c["fam"], c["target"]) in tix and key in c: v[tix[(c["fam"], c["target"])]] = c[key]
        return v
    UD = np.array([vec(p, "uD") for p in tr]); UD0 = np.nan_to_num(np.clip(UD, -6, 6)); R1 = np.array([[rew(u, s) if np.isfinite(u) and np.isfinite(s) else np.nan for u, s in zip(vec(p, "uH1"), vec(p, "sH1"))] for p in tr]); tmean = np.nan_to_num(np.nanmean(R1, axis=0))
    print(f"\n===== {kind}: training entities {len(tr)}, targets {len(targets)}")
    for split, own, other in (("val", "H1", "H2"), ("test", "H2", "H1")):
        res = collections.defaultdict(list); cl = []; rnd = random.Random(0)
        for p in sorted(ents):
            x = ents[p]
            if x["split"] != split: continue
            train_names = {q.split("_", 1)[1] for q in P if P[q]["split"] == "train"}
            cs = [c for c in x["cands"] if all(k in c for k in ("uD", "sD", "u" + own, "s" + own, "u" + other, "s" + other)) and c["sD"] <= SMAX and c["target"] not in train_names and (c["fam"], c["target"]) in tix]
            if len(cs) < 3 * B: continue
            idx = [tix[(c["fam"], c["target"])] for c in cs]; uD = np.clip(np.array([c["uD"] for c in cs]), -6, 6); r = np.array([rew(c["u" + own], c["s" + own]) for c in cs]); ro = np.array([rew(c["u" + other], c["s" + other]) for c in cs]); n = len(cs)
            res["random"].append(float(np.mean([r[rnd.sample(range(n), B)].sum() for _ in range(200)])))
            res["static_mean"].append(float(r[np.argsort(-tmean[idx])[:B]].sum()))
            seen = []; left = list(range(n)); tot = 0.0
            for step in range(B):
                if not seen: j = left[int(np.argmax(tmean[[idx[i] for i in left]] + np.nanvar(UD0[:, [idx[i] for i in left]], axis=0)))]
                else:
                    X = UD0[:, [idx[i] for i in seen]]; lam = 3.0; A = np.linalg.solve(X.T @ X + lam * np.eye(len(seen)), X.T); Y = UD0[:, [idx[i] for i in left]]; W = A @ Y; pred = uD[seen] @ W; rv = ((Y - X @ W) ** 2).mean(axis=0)
                    j = left[int(np.argmax(pred ** 2 + rv))]
                tot += r[j]; seen.append(j); left.remove(j)
            res["adaptive_ridge"].append(tot)
            res["greedy_same"].append(float(r[np.argsort(-(uD ** 2 - np.array([c["sD"] for c in cs]) ** 2))[:B]].sum()))
            res["other_region"].append(float(r[np.argsort(-ro)[:B]].sum())); res["oracle"].append(float(np.sort(r)[-B:].sum())); res["menu"].append(n); cl.append(x["cluster"])
        if not cl: continue
        print(f"  {split} ({own}): entities {len(cl)}, median menu {int(np.median(res['menu']))}, budget {B} | total reward of the {B} queries")
        for k in ("random", "static_mean", "adaptive_ridge", "greedy_same", "other_region", "oracle"): print(f"     {k:15s} {np.mean(res[k]):6.2f}   vs random {boot(res[k], res['random'], cl)}" + ("" if k != "adaptive_ridge" else f"   vs static_mean {boot(res[k], res['static_mean'], cl)}"))
