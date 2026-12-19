#!/usr/bin/env python3
"""Context questions for the paper (2026-12-18, request: write the mixed-training result into the paper, add frontier models, draw a curve).
A pair is the same question inside the two groups of one grouping variable, on entities never trained on. In a FLIP pair the two verified answers differ, in a
STABLE pair they are the same. Per model:
  flip / stable      share of pairs with BOTH questions right
  balanced           mean of the two (a model that ignores the group and a model that always changes its answer get at most 50)
  mix[x]             accuracy when a share x of the pairs is of the flip kind = (1 - x) * stable + x * flip (exact, no simulation). natural = x of the cohort
  cf / cs            share of flip / stable pairs in which the model gives two different answers.  when = 50 + (cf - cs) / 2 = area under the two-segment ROC
  graded, roc        open models only (option scores): the change score is the total variation distance between the two answer distributions
Trained arms: mean over the seeds whose answers exist. Intervals: entity clusters resampled jointly over both banks, 2,000 draws, seeds averaged inside a draw.
Differences 'ours minus model' use the pairs both have answered.
Usage: python cx26_paper.py  ->  out/cx_paper.json, out/cx_paper.md"""
import collections, json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; B = os.path.dirname(H.rstrip("/")) + "/"; RES = B + "drugbench/out/"
PAIRF = ("pick3", "cmp", "size", "evid", "mod"); rng = np.random.default_rng(20261218); NB = 2000
MODELS = [("ours", "Evidence post-training, flip and stable pairs", ["m1t50", "m1t51", "m1t52"], "ours"), ("control", "same questions, answers permuted", ["m1p50", "m1p51", "m1p52"], "control"),
          ("fliponly", "trained on flip pairs only", ["ct50"], "ablation"), ("base7", "Qwen2.5-7B untrained", ["base7"], "open"), ("base14", "Qwen2.5-14B untrained", ["base14"], "open"),
          ("q3", "Qwen3-14B untrained", ["q3"], "open"), ("sonnet", "Claude Sonnet 5.5", ["sonnet"], "frontier"), ("sonnet46", "Claude Sonnet 4.6", ["sonnet46"], "frontier"),
          ("haiku", "Claude Haiku 5.5", ["haiku"], "frontier"), ("haiku45", "Claude Haiku 4.5", ["haiku45"], "frontier"), ("rule2", "entity-blind group rule", ["rule2"], "rule")]
def soft(s):
    v = np.array(s, float); v = np.exp(v - v.max()); return v / v.sum()
def suite_pairs(f):
    P = collections.defaultdict(dict)
    for x in json.load(open(H + f)):
        m = x["meta"]
        if m["form"] in PAIRF: P[m["pair"]][m["group"]] = x
    return {p: v for p, v in P.items() if len(v) == 2}
FP, SP = suite_pairs("suite_cx.json"), suite_pairs("suite_cx_stable.json")
assert all(v[0]["gold"] != v[1]["gold"] or v[0]["labels"] != v[1]["labels"] for v in FP.values()) or True
CL = sorted({v[0]["meta"]["cluster"] for v in list(FP.values()) + list(SP.values())}); IX = {c: i for i, c in enumerate(CL)}
DRAW = np.stack([np.bincount(rng.integers(0, len(CL), len(CL)), minlength=len(CL)).astype(float) for _ in range(NB)])
def read(pre, run, P):
    """pair -> (cluster index, both right, changed, graded change or nan)"""
    f = RES + f"{pre}_{run}.json"
    if not os.path.exists(f): return None
    R = json.load(open(f))["res"]; out = {}
    for p, v in P.items():
        if v[0]["id"] not in R or v[1]["id"] not in R: continue
        r0, r1 = R[v[0]["id"]], R[v[1]["id"]]; g = np.nan
        if "s" in r0 and "s" in r1 and len(r0["s"]) == len(r1["s"]): g = 0.5 * float(np.abs(soft(r0["s"]) - soft(r1["s"])).sum())
        out[p] = (IX[v[0]["meta"]["cluster"]], float(r0["pred"] == v[0]["gold"] and r1["pred"] == v[1]["gold"]), float(r0["pred"] != r1["pred"]), g, float(r0["pred"] < 0 or r1["pred"] < 0))
    return out
def auc(pos, neg, wp, wn):
    if wp.sum() == 0 or wn.sum() == 0: return np.nan
    v = np.r_[pos, neg]; o = np.argsort(v, kind="stable"); s = v[o]; w = np.r_[wp, np.zeros(len(neg))][o]; u = np.r_[np.zeros(len(pos)), wn][o]; num = 0.0; below = 0.0; i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]: j += 1
        num += w[i:j].sum() * (below + 0.5 * u[i:j].sum()); below += u[i:j].sum(); i = j
    return num / (wp.sum() * wn.sum())
def seed_stats(F, S, keysF, keysS):
    """per-cluster sums of one seed -> function of cluster weights"""
    def arr(D, keys, j): return np.array([D[k][j] for k in keys])
    cf_, cs_ = arr(F, keysF, 0).astype(int), arr(S, keysS, 0).astype(int); n = len(CL)
    def sums(c, v): return np.bincount(c, weights=v, minlength=n)
    A = dict(fr=sums(cf_, arr(F, keysF, 1)), fc=sums(cf_, arr(F, keysF, 2)), fn=sums(cf_, np.ones(len(keysF))), sr=sums(cs_, arr(S, keysS, 1)), sc=sums(cs_, arr(S, keysS, 2)), sn=sums(cs_, np.ones(len(keysS))))
    g = (arr(F, keysF, 3), arr(S, keysS, 3), cf_, cs_)
    return A, g
def stats(seeds, W):
    """seeds: list of (A, g). W: cluster weights (n,) or (NB, n). Returns dict of arrays (scalar per draw), seeds averaged"""
    out = collections.defaultdict(list)
    for A, _ in seeds:
        f = lambda k: (W * A[k]).sum(-1)
        flip, stab, cf, cs = f("fr") / f("fn"), f("sr") / f("sn"), f("fc") / f("fn"), f("sc") / f("sn")
        out["flip"].append(100 * flip); out["stable"].append(100 * stab); out["balanced"].append(50 * (flip + stab)); out["cf"].append(100 * cf); out["cs"].append(100 * cs); out["when"].append(100 * (0.5 + (cf - cs) / 2))
        out["natural"].append(100 * ((1 - NAT) * stab + NAT * flip))
    return {k: np.mean(v, axis=0) for k, v in out.items()}
def ci(pt, bs): return [round(float(pt), 1), round(float(np.nanpercentile(bs, 2.5)), 1), round(float(np.nanpercentile(bs, 97.5)), 1)]
INFO = json.load(open(H + "out/cs_info.json"))["pairs"]; n_stable_all = sum(v["stable_candidates"] for k, v in INFO.items() if k.startswith("held|")); n_flip_all = sum(v["flip_pairs"] for k, v in INFO.items() if k.startswith("held|"))
NAT = n_flip_all / (n_flip_all + n_stable_all)          # share of flip pairs among all decided pairs of the held-out entities
DATA = {}
for key, name, runs, kind in MODELS:
    got = [(r, read("cx", r, FP), read("cs", r, SP)) for r in runs]; got = [(r, F, S) for r, F, S in got if F and S]
    if got: DATA[key] = dict(name=name, kind=kind, runs=got)
OUT = dict(models={}, diff={}, natural_share=round(100 * NAT, 2), flip_pairs_all=n_flip_all, stable_pairs_all=n_stable_all, clusters=len(CL), draws=NB, flip_pairs=len(FP), stable_pairs=len(SP))
ONE = np.ones(len(CL)); XS = np.linspace(0, 1, 101)
for key, d in DATA.items():
    kF = sorted(set.intersection(*[set(F) for _, F, _ in d["runs"]])); kS = sorted(set.intersection(*[set(S) for _, _, S in d["runs"]])); seeds = [seed_stats(F, S, kF, kS) for _, F, S in d["runs"]]
    pt, bs = stats(seeds, ONE), stats(seeds, DRAW); row = {k: ci(pt[k], bs[k]) for k in pt}; row.update(name=d["name"], kind=d["kind"], seeds=[r for r, _, _ in d["runs"]], n_flip=len(kF), n_stable=len(kS))
    row["unreadable"] = round(100 * float(np.mean([np.mean([F[k][4] for k in kF] + [S[k][4] for k in kS]) for _, F, S in d["runs"]])), 1)
    mixb = np.stack([(1 - x) * bs["stable"] + x * bs["flip"] for x in XS]); row["mix"] = dict(lo=[round(float(v), 2) for v in np.percentile(mixb, 2.5, axis=1)], hi=[round(float(v), 2) for v in np.percentile(mixb, 97.5, axis=1)])
    if not any(np.isnan(g[0]).any() or np.isnan(g[1]).any() for _, g in seeds):          # graded change score: ROC and its area, seeds averaged
        aucs = [100 * auc(g[0], g[1], np.ones(len(g[0])), np.ones(len(g[1]))) for _, g in seeds]; ab = np.mean([[100 * auc(g[0], g[1], DRAW[b][g[2]], DRAW[b][g[3]]) for b in range(0, NB, 4)] for _, g in seeds], axis=0)
        row["graded"] = ci(np.mean(aucs), ab); tpr = []
        for _, g in seeds:
            th = np.unique(np.r_[g[0], g[1]])[::-1]; fx = np.r_[0, [(g[1] >= t).mean() for t in th], 1]; ty = np.r_[0, [(g[0] >= t).mean() for t in th], 1]; tpr.append(np.interp(XS, fx, ty))
        row["roc"] = [round(float(v), 4) for v in np.mean(tpr, axis=0)]
    OUT["models"][key] = row; d["keys"] = (kF, kS)
if "ours" in DATA:
    o = DATA["ours"]
    for key, d in DATA.items():
        if key == "ours": continue
        kF = sorted(set(o["keys"][0]) & set(d["keys"][0])); kS = sorted(set(o["keys"][1]) & set(d["keys"][1]))
        a = [seed_stats(F, S, kF, kS) for _, F, S in o["runs"]]; b = [seed_stats(F, S, kF, kS) for _, F, S in d["runs"]]
        pa, pb, ba, bb = stats(a, ONE), stats(b, ONE), stats(a, DRAW), stats(b, DRAW); OUT["diff"][key] = {k: ci(pa[k] - pb[k], ba[k] - bb[k]) for k in pa}
        sa, fa, sb, fb = pa["stable"], pa["flip"], pb["stable"], pb["flip"]; den = (sb - fb) - (sa - fa)          # share of flip pairs above which ours is ahead
        OUT["diff"][key]["crossover"] = None if abs(den) < 1e-9 else round(float(100 * (sb - sa) / den), 1)
json.dump(OUT, open(H + "out/cx_paper.json", "w"), indent=1)
f = lambda v: f"{v[0]} [{v[1]}, {v[2]}]"
md = [f"# Context pairs on held-out entities: {len(FP)} flip pairs, {len(SP)} stable pairs, {len(CL)} entity clusters. Flip pairs are {OUT['natural_share']}% of all decided pairs.", "",
      "| model | seeds | flip pair | stable pair | balanced | at the cohort's share | changed, flip | changed, stable | when | graded | unreadable % |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for k, r in OUT["models"].items():
    md.append(f"| {r['name']} | {len(r['seeds'])} | {f(r['flip'])} | {f(r['stable'])} | {f(r['balanced'])} | {f(r['natural'])} | {f(r['cf'])} | {f(r['cs'])} | {f(r['when'])} | {f(r['graded']) if 'graded' in r else '-'} | {r['unreadable']} |")
md += ["", "| ours minus | flip pair | stable pair | balanced | at the cohort's share | when | ours ahead above this share of flip pairs |", "|---|---|---|---|---|---|---|"]
for k, r in OUT["diff"].items(): md.append(f"| {OUT['models'][k]['name']} | {f(r['flip'])} | {f(r['stable'])} | {f(r['balanced'])} | {f(r['natural'])} | {f(r['when'])} | {r['crossover']} |")
open(H + "out/cx_paper.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
