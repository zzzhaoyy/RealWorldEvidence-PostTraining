"""Paired differences on the 600-question frontier sample (d46/d47): three-option accuracy weighted to the full test set's share of
'no clear difference', and the two components. Arms: Sonnet asked (d46), Sonnet told the answer rule (d47), Sonnet rule + 8 solved
training examples (d47), Haiku rule, and the trained 7B (mean of sft_s0 / sft_s1). Intervals: entity clusters resampled (a question
counts with the product of its clusters' multiplicities), 2,000 draws. Output out/frontier_rule_diffs.json (aggregates only)."""
import json, os, random, numpy as np
H = "/path/to/workspace/rwe_ukb_expansion_20261130/downstream/"
S = json.load(open(H + "suite.json"))
ALLQ = [x for x in S if x["core"] and x["set"] in ("ukb_test_within", "ukb_test_cross")]; rng = random.Random(0); samp = {}
for st, cond in (("none", lambda x: x["gold"] == 2), ("dir", lambda x: x["gold"] != 2)):          # identical to d46 / d47
    for form in ("ukb_test_within", "ukb_test_cross"):
        samp[f"{st}_{form[9:]}"] = rng.sample(sorted([x for x in ALLQ if cond(x) and x["set"] == form], key=lambda x: x["id"]), 150)
share = sum(x["gold"] == 2 for x in ALLQ) / len(ALLQ)
items = [x for k in samp for x in samp[k]]; ids = [x["id"] for x in items]; gold = np.array([x["gold"] for x in items])
stratum = np.array([k for k in samp for _ in samp[k]])
def cl(m):
    cs = m["clusters"] if "clusters" in m else [m["cluster"]] + ([m["cluster_b"]] if "cluster_b" in m else [])
    return list(dict.fromkeys(str(c) for c in cs))
CL = [cl(x["meta"]) for x in items]; U = sorted({c for c_ in CL for c in c_}); ix = {c: i for i, c in enumerate(U)}
pred = {}
d46 = {}
for l in open(H + "out/frontier_paper3_calls.jsonl"):
    r = json.loads(l)
    if r["order"] == 0: d46[(r["model"], r["id"])] = {"A": 0, "B": 1, "C": 2}.get(r["letter"])
pred["sonnet_asked"] = np.array([d46[("claude-sonnet-5-5", i)] for i in ids], dtype=float)
d47 = {}
for l in open(H + "out/frontier_paper3_rule_calls.jsonl"):
    r = json.loads(l); d47[(r["arm"], r["model"], r["id"])] = {"A": 0, "B": 1, "C": 2}.get(r["letter"])
pred["sonnet_rule"] = np.array([d47[("rule", "claude-sonnet-5-5", i)] for i in ids], dtype=float)
pred["haiku_rule"] = np.array([d47[("rule", "claude-haiku-5-5", i)] for i in ids], dtype=float)
pred["sonnet_rule_ex"] = np.array([d47[("rule+ex", "claude-sonnet-5-5", i)] for i in ids], dtype=float)
right = {k: (v == gold).astype(float) for k, v in pred.items()}
for s in ("sft_s0", "sft_s1"):
    d = json.load(open(H + f"out/{s}.json")); p = dict(zip(d["ids"], d["pred"])); right[s] = np.array([float(p[i] == g) for i, g in zip(ids, gold)])
right["sft_mean"] = (right["sft_s0"] + right["sft_s1"]) / 2
def stat(v, w):          # weighted three-option accuracy, 'none' recall, direction accuracy; w = per-question weights
    o = {}
    for k in samp: m = stratum == k; o[k] = (v[m] * w[m]).sum() / w[m].sum()
    none = (o["none_within"] + o["none_cross"]) / 2; dr = (o["dir_within"] + o["dir_cross"]) / 2
    return np.array([100 * (share * none + (1 - share) * dr), 100 * none, 100 * dr])
one = np.ones(len(ids)); R = np.random.default_rng(0); W = []
for _ in range(2000):
    cnt = np.bincount(R.integers(0, len(U), len(U)), minlength=len(U)); W.append(np.array([np.prod([cnt[ix[c]] for c in c_]) for c_ in CL], dtype=float))
out = {"n": len(ids), "clusters": len(U), "share_none": share, "point": {k: stat(v, one).round(2).tolist() for k, v in right.items()}, "diff": {}}
for a, b in (("sonnet_rule", "sonnet_asked"), ("sonnet_rule_ex", "sonnet_asked"), ("sonnet_rule_ex", "sonnet_rule"), ("sonnet_rule_ex", "sft_mean"), ("sonnet_rule", "sft_mean"), ("haiku_rule", "sft_mean")):
    pt = stat(right[a], one) - stat(right[b], one); bs = np.array([stat(right[a], w) - stat(right[b], w) for w in W if all(w[stratum == k].sum() > 0 for k in samp)])
    out["diff"][f"{a}-{b}"] = [[round(float(pt[j]), 2), round(float(np.percentile(bs[:, j], 2.5)), 2), round(float(np.percentile(bs[:, j], 97.5)), 2)] for j in range(3)]
p = H + "out/frontier_rule_diffs.json"; json.dump(out, open(p, "w"), indent=1); os.chmod(p, 0o600)
for k, v in out["point"].items(): print(f"{k:18s} all {v[0]:5.1f}  none {v[1]:5.1f}  dir {v[2]:5.1f}")
for k, v in out["diff"].items(): print(f"{k:32s}", "  ".join(f"{n} {x[0]:+.1f} [{x[1]:+.1f}, {x[2]:+.1f}]" for n, x in zip(("all", "none", "dir"), v)))
