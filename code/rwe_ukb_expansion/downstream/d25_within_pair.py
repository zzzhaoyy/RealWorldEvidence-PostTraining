#!/usr/bin/env python3
"""Pair-balanced comparison accuracy and its restricted semantic-choice reference (2026-12-03).

One-entity form: group directional questions by (family, unordered target pair). A rule choosing the same SEMANTIC target throughout a group, independently of
entity and displayed option order, scores exactly 50: it is right on one canonical-winner class and wrong on the other. The target rule of d23/d24 satisfies
this restriction. Two-entity groups analogously fix (family, unordered entity pair); a fixed semantic entity choice independent of target and order scores 50.
This is not a bound for every entity-blind/target-blind algorithm: scoring uses the original displayed order, and always-A/B can exceed 50 when order varies
within a group. Above 50 alone therefore does not establish entity-target knowledge; interpretation also requires the matched-question label controls.

Computed on the 'mixed' pairs only (both answers occur in the test set), in forced choice (the two direction options). The --json output also holds the same score for
the model's actual three-option answer ('bal3', 'diff3'): the same fixed-semantic-choice rules cannot exceed 50 there, since choosing 'no clear difference'
throughout a group is wrong on every directional question. This is not a bound on order-dependent rules. Pairs are weighted by their smaller winner class.
Intervals: clusters of test entities resampled (a question counts with the product of the multiplicities of its DISTINCT clusters). Aggregates only.
Usage: python d25_within_pair.py <run> [<run> ...]           (a name ending in '*' averages the run and its replicates _r1, _r2 / _s0, _s1, _s2)
       python d25_within_pair.py --diff <a> <b> [<a> <b> ...]   difference a minus b, interval from the same resamples
       python d25_within_pair.py --json                         fixed list of runs and differences -> out/within_pair.json (read by pt2_numbers.py)"""
import json, os, sys, collections, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; S = json.load(open(H + "suite.json"))
def key(x):
    m = x["meta"]; return (m["family"],) + tuple(sorted((str(m["pid"]), str(m["pid_b"])) if "pid_b" in m else (str(m["a"]), str(m["b"]))))
def win(x): m = x["meta"]; return str([m["pid"], m["pid_b"]][x["gold"]] if "pid_b" in m else [m["a"], m["b"]][x["gold"]])
def cl(x):
    m = x["meta"]
    cs = m["clusters"] if "clusters" in m else [m["cluster"]] + ([m["cluster_b"]] if "cluster_b" in m else [])
    return list(dict.fromkeys(str(c) for c in cs))  # shared endpoint cluster counts once, not squared
def build(name, core=True):
    Q = [x for x in S if (x["core"] or not core) and x["set"] == name and x["gold"] != 2]; G = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, x in enumerate(Q): G[key(x)][win(x)].append(i)
    G = {k: [np.array(i) for i in v.values()] for k, v in G.items() if len(v) == 2}
    C = [cl(x) for x in Q]; names = sorted({c for cs in C for c in cs}); ix = {c: i for i, c in enumerate(names)}; K = max(len(c) for c in C); M = np.full((len(Q), K), len(names))
    for r, cs in enumerate(C): M[r, :len(cs)] = [ix[c] for c in cs]
    return dict(Q=Q, G=G, M=M, nc=len(names), npairs=len({key(x) for x in Q}), nq=int(sum(len(i) for g in G.values() for i in g)))
# MIMIC: the runs of the main table answer every MIMIC test question ('MIMIC ...'); the variety runs (div_*) answer the core subset only ('MIMIC core ...', few mixed pairs)
DATA = {"UKB one-entity": build("ukb_test_within"), "UKB two-entity": build("ukb_test_cross"), "MIMIC one-entity": build("mimic_test_within", False), "MIMIC two-entity": build("mimic_test_cross", False),
        "MIMIC core one-entity": build("mimic_test_within"), "MIMIC core two-entity": build("mimic_test_cross")}
BLIND = {"one-entity": "fixed semantic target per pair", "two-entity": "fixed semantic entity per pair"}
def bal(v, G, w=None):
    num = den = 0.0
    for a, b in G.values():
        if w is None: sa, sb, n = v[a].mean(), v[b].mean(), min(len(a), len(b))
        else:
            wa, wb = w[a].sum(), w[b].sum()
            if wa == 0 or wb == 0: continue
            sa, sb, n = (v[a] * w[a]).sum() / wa, (v[b] * w[b]).sum() / wb, min(wa, wb)
        num += n * (sa + sb) / 2; den += n
    return 100 * num / den if den else float("nan")          # a resample can leave no mixed pair (small MIMIC sets); such resamples are dropped
_cache = {}
def one(a, co):
    if a not in _cache: d = json.load(open(H + f"out/{a}.json")); _cache[a] = dict(zip(d["ids"], d["s0"]))
    s = _cache[a]; return np.array([float(int(np.argmax(s[x["id"]][:2])) == x["gold"]) for x in DATA[co]["Q"]])
_cache3 = {}
def one3(a, co):   # the model's actual answer among three options (position-free 'pred'); 'no clear difference' counts as wrong
    if a not in _cache3: d = json.load(open(H + f"out/{a}.json")); _cache3[a] = dict(zip(d["ids"], d["pred"]))
    p = _cache3[a]; return np.array([float(p[x["id"]] == x["gold"]) for x in DATA[co]["Q"]])
def weights(co, n=2000):
    d = DATA[co]; rng = np.random.default_rng(0)
    for _ in range(n): m = np.append(np.bincount(rng.integers(0, d["nc"], d["nc"]), minlength=d["nc"]), 1).astype(float); yield m[d["M"]].prod(1)
def boot(co, v, vb=None):
    G = DATA[co]["G"]; out = [bal(v, G, w) - (bal(vb, G, w) if vb is not None else 0) for w in weights(co)]
    return float(bal(v, G) - (bal(vb, G) if vb is not None else 0)), float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))
def runs_of(a, co=None):   # the finished runs behind a name; with co, only if they answer every question of that set
    r = [a] if not a.endswith("*") else [a[:-1]] + [a[:-1] + s for s in ("_r1", "_r2", "_s0", "_s1", "_s2")]; r = [b for b in r if os.path.exists(H + f"out/{b}.json")]
    if co is None or not r: return r
    for b in r:
        if b not in _cache: d = json.load(open(H + f"out/{b}.json")); _cache[b] = dict(zip(d["ids"], d["s0"]))
    return r if all(x["id"] in _cache[b] for b in r for x in DATA[co]["Q"]) else []
def mean_runs(a, co): return np.mean([one(b, co) for b in runs_of(a, co)], axis=0)
if __name__ == "__main__":
    A = sys.argv[1:]
    if A and A[0] == "--json":
        ARMS = ["base", "sft*", "sft_s0", "sft_s1", "ukb_only", "mimic_only", "sft_all", "sft_alld", "base14", "sft14", "base_q3", "sft_q3", "div_K7_all*", "div_RB*", "div_RX*", "div_F_W", "div_F_X",
                "sft_INV", "sft_SHF", "sft_RND", "sft_WGS", "sft_GX*", "sft_WGX*"]          # label controls (t20/t21/t22): inverted, shuffled, random, permuted inside groups; GX/WGX matched pair
        DIFF = [("sft*", "base"), ("sft*", "sft_WGS"), ("sft_s0", "base"), ("ukb_only", "base"), ("mimic_only", "base"), ("sft14", "base14"), ("sft_q3", "base_q3"), ("div_K7_all*", "base"), ("div_RB*", "div_K7_all*"), ("div_RX*", "div_K7_all*"),
                ("sft_GX*", "sft_WGX*"), ("sft_GX*", "base"), ("sft_WGX*", "base"), ("sft_s0", "sft_WGS"), ("sft_WGS", "base"), ("sft_SHF", "base"), ("sft_RND", "base"), ("sft_INV", "base")]
        J = {"sets": {co: dict(questions=len(d["Q"]), pairs=d["npairs"], mixed_pairs=len(d["G"]), mixed_questions=d["nq"]) for co, d in DATA.items()}, "bal": {}, "runs": {}, "nruns": {}, "diff": {}}
        for co in DATA:
            for a in ARMS:
                if runs_of(a, co): J["bal"][f"{co}|{a}"] = list(boot(co, mean_runs(a, co))); J["runs"][f"{co}|{a}"] = [float(bal(one(b, co), DATA[co]["G"])) for b in runs_of(a, co)]; J["nruns"][a] = len(runs_of(a, co))
            for a, b in DIFF:
                if runs_of(a, co) and runs_of(b, co): J["diff"][f"{co}|{a}-{b}"] = list(boot(co, mean_runs(a, co), mean_runs(b, co)))
        for k in list(J["bal"]): J["bal"][k][0] = float(np.mean(J["runs"][k]))          # the point value is the mean of the single-run values
        J["bal3"] = {}; J["diff3"] = {}
        for co in DATA:
            for a in ARMS:
                if runs_of(a, co): J["bal3"][f"{co}|{a}"] = float(np.mean([bal(one3(b, co), DATA[co]["G"]) for b in runs_of(a, co)]))
            for a, b in DIFF:
                if runs_of(a, co) and runs_of(b, co): J["diff3"][f"{co}|{a}-{b}"] = list(boot(co, np.mean([one3(r, co) for r in runs_of(a, co)], axis=0), np.mean([one3(r, co) for r in runs_of(b, co)], axis=0)))
        # the question-variety experiment on this score (UK Biobank, both forms). A group is a list of arms; its value is the mean over the arms of the mean over their runs.
        K1 = ["div_K1_C2D", "div_K1_C2B", "div_K1_B2C"]; K2 = ["div_K2_C2D_C2B", "div_K2_C2D_B2C", "div_K2_C2B_B2C"]
        VG = dict(base=["base"], one=K1, two=K2, three=["div_K3_dis"], seven=["div_K7_all"], n450=["div_N450"], n900=["div_N900"], n3600=["div_N3600"], onebig=["div_K1_C2D_big", "div_K1_B2C_big"])
        def vruns(a): return [b for b in [a, a + "_r1", a + "_r2", a + "_s1"] if os.path.exists(H + f"out/{b}.json")]
        def vmean(g, co): return np.mean([np.mean([one(r, co) for r in vruns(a)], axis=0) for a in VG[g]], axis=0)       # per-question mean answer correctness of the group
        def vbal(g, co): return float(np.mean([np.mean([bal(one(r, co), DATA[co]["G"]) for r in vruns(a)]) for a in VG[g]]))
        J["variety"] = {}; J["variety_runs"] = {g: int(sum(len(vruns(a)) for a in VG[g])) for g in VG}
        for co in ("UKB one-entity", "UKB two-entity"):
            V = {g: vmean(g, co) for g in VG}; J["variety"][co] = dict(bal={g: vbal(g, co) for g in VG}, acc={g: float(100 * V[g].mean()) for g in VG}, diff={}, acc_diff={})
            for a, b in (("seven", "one"), ("three", "one"), ("two", "one"), ("n3600", "n450"), ("one", "base"), ("seven", "base"), ("onebig", "n450")):
                J["variety"][co]["diff"][f"{a}-{b}"] = list(boot(co, V[a], V[b])); J["variety"][co]["acc_diff"][f"{a}-{b}"] = float(100 * (V[a].mean() - V[b].mean()))
            # one family practised or not: pair-balanced accuracy on the mixed pairs of that family alone
            fam = {}
            for f in ("C2D", "C2B"):
                Gf = {k: v for k, v in DATA[co]["G"].items() if k[0] == f}
                if not Gf: continue
                fb = lambda a: float(np.mean([bal(one(r, co), Gf) for r in vruns(a)]))
                fam[f] = dict(pairs=len(Gf), questions=int(sum(len(i) for g in Gf.values() for i in g)), base=fb("base"), practised=fb("div_K1_" + f), unpractised=[fb(a) for a in K1 if a != "div_K1_" + f], seven=fb("div_K7_all"))
            J["variety"][co]["family"] = fam
        json.dump(J, open(H + "out/within_pair.json", "w"), indent=1); print("-> out/within_pair.json", len(J["bal"]), "values,", len(J["diff"]), "differences"); sys.exit()
    if A and A[0] == "--diff":
        for co in DATA:
            print(co)
            for a, b in zip(A[1::2], A[2::2]):
                if runs_of(a, co) and runs_of(b, co): d, lo, hi = boot(co, mean_runs(a, co), mean_runs(b, co)); print(f"  {a} ({len(runs_of(a))} runs)  minus  {b} ({len(runs_of(b))} runs):  {d:+.1f} [{lo:+.1f}, {hi:+.1f}]")
        sys.exit()
    for co, d in DATA.items():
        print(f"\n{co}: {len(d['Q'])} directional test questions in {d['npairs']} pairs; mixed pairs {len(d['G'])} holding {d['nq']} questions")
        print(f"  {BLIND[co.split()[-1]]:40s}{'':5s}{50.0:10.1f}   (by construction)"); print(f"  {'':40s}{'runs':>5s}{'balanced':>10s}   95% interval (mean of the runs)")
        for a in A:
            rs = runs_of(a, co)
            if not rs: print(f"  {a:40s}  (not finished, or does not answer this set)"); continue
            V = [one(b, co) for b in rs]; _, lo, hi = boot(co, np.mean(V, axis=0)); m = np.mean([bal(v, d["G"]) for v in V])
            print(f"  {a:40s}{len(rs):5d}{m:10.1f}   [{lo:.1f}, {hi:.1f}]" + ("   single runs " + " ".join(f"{bal(v, d['G']):.1f}" for v in V) if len(rs) > 1 else ""))
