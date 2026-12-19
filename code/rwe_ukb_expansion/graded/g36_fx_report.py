#!/usr/bin/env python3
"""Report of the RL redo after the audit of 2026-12-12 (items R01 / T1, T3, R04 / T2). No model, no data access: reads graded/out, out_val and receipts.

Grid (every run: 50 steps, learning rate 2e-5, a NEW rank-32 adapter on the merged supervised start, explicit reward_se on every row):
  top recipe   start sft_all2            RL fx_rl_s{0,1,2}        permuted rewards fx_perm_s{0,1,2}     matched supervised fx_sup_s{0,1,2}
  all designs  start alld, alld_s1, _s2  RL fx_alld_rl_s{0,1,2}                                          matched supervised fx_alld_sup_s{0,1,2}
Scores: comparisons answered from two numeric answers (the larger absolute value wins, a tie counts one half; 'strict' counts a tie as wrong), test and validation
entities, one entity with two targets (within) and two entities with one target (cross); the numeric score on test.
Differences are PAIRED BY SEED (RL seed s minus supervised seed s, then the mean over seeds) and resample related-entity clusters (a question is weighted by the
product of the multiplicities of its distinct clusters; 4,000 draws; seeds are not resampled).
The script prints no score until every run of the grid has its test output, its validation output and its receipt:  python g36_fx_report.py [--status]  ->  out/fx_report.json"""
import json, os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; SEEDS = (0, 1, 2)
GRID = {"top": dict(start=["sft_all2"] * 3, rl=[f"fx_rl_s{s}" for s in SEEDS], perm=[f"fx_perm_s{s}" for s in SEEDS], sup=[f"fx_sup_s{s}" for s in SEEDS]),
        "alld": dict(start=["alld", "alld_s1", "alld_s2"], rl=[f"fx_alld_rl_s{s}" for s in SEEDS], sup=[f"fx_alld_sup_s{s}" for s in SEEDS])}
RUNS = sorted({r for g in GRID.values() for k in ("rl", "perm", "sup") for r in g.get(k, [])})
have = {r: all(os.path.exists(H + p) for p in (f"out/{r}.json", f"out_val/{r}.json", f"receipts/{r}.json")) for r in RUNS}
print(f"grid: {sum(have.values())} of {len(RUNS)} runs complete (test output, validation output, receipt)")
if "--status" in sys.argv or not all(have.values()): print("missing:", [r for r in RUNS if not have[r]]); raise SystemExit
def derived(name, split): return json.load(open(H + ("out/" if split == "test" else "out_val/") + name + ".json"))["derived"]
def boot(clusters, v, B=4000, seed=0):
    """mean and 95% interval of v, resampling clusters; a question is weighted by the product of the multiplicities of its distinct clusters."""
    names = sorted({c for cs in clusters for c in cs}); ix = {c: i for i, c in enumerate(names)}; rng = np.random.default_rng(seed); M = np.zeros((len(v), len(names)), bool)
    for i, cs in enumerate(clusters): M[i, [ix[c] for c in set(cs)]] = True
    out = []
    for _ in range(B):
        m = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)).astype(float); w = np.prod(np.where(M, m[None, :], 1.0), 1)
        if w.sum() > 0: out.append(float((w * v).sum() / w.sum()))
    return [round(float(np.mean(v)), 2), round(float(np.percentile(out, 2.5)), 2), round(float(np.percentile(out, 97.5)), 2)]
J = dict(rule="paired by seed, clusters resampled, 4,000 draws, seeds not resampled", grid=GRID, receipts={r: json.load(open(H + f"receipts/{r}.json")) for r in RUNS}, scores={}, diffs={})
for g, G in GRID.items():
    for split in ("test", "val"):
        base = derived(G["start"][0], split); cl = [[d["cluster"]] + ([d["cluster_b"]] if d.get("cluster_b") else []) for d in base]; qid = [d["qid"] for d in base]
        def ok(name, strict=False):
            d = derived(name, split); assert [x["qid"] for x in d] == qid, (name, split); v = np.array([x["ok"] for x in d], float); return 100 * (v == 1) if strict else 100 * v
        for form in ("within", "cross"):
            m = np.array([d["form"] == form for d in base]); c = [x for x, t in zip(cl, m) if t]
            for strict in (False, True):
                A = {k: np.array([ok(r, strict)[m] for r in G[k]]) for k in G}; key = f"{g}|{split}|{form}|{'strict' if strict else 'half'}"
                J["scores"][key] = dict(n=int(m.sum()), **{k: dict(mean=round(float(A[k].mean()), 2), seeds=[round(float(x.mean()), 2) for x in A[k]]) for k in A})
                pairs = [("rl", "sup"), ("sup", "start"), ("rl", "start")] + ([("rl", "perm"), ("perm", "sup")] if "perm" in G else [])
                J["diffs"][key] = {f"{a}-{b}": boot(c, (A[a] - A[b]).mean(0)) for a, b in pairs}
    S = {k: [json.load(open(H + f"out/{r}.json"))["summary"]["test"] for r in G[k]] for k in G}
    J["scores"][f"{g}|numeric"] = {k: [round(float(np.average([x[f]["score"] for f in x if f.startswith("num_")], weights=[x[f]["n"] for f in x if f.startswith("num_")])), 2) for x in S[k]] for k in S}
json.dump(J, open(H + "out/fx_report.json", "w"), indent=1)
for k, v in J["scores"].items():
    if "numeric" in k: print(f"{k:28s}", v)
    elif k.endswith("half"): print(f"{k:28s} n {v['n']:5d} | " + " | ".join(f"{a} {v[a]['mean']:5.1f} {v[a]['seeds']}" for a in v if a != "n") + " || " + "  ".join(f"{a} {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]" for a, d in J["diffs"][k].items()))
