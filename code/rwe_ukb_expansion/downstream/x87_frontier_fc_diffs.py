"""Paired forced-choice differences on the d43 frontier sample (2026-12-08, review: 'frontier comparison not like-for-like, no intervals').
Same questions, same scoring as d43 (asked option order; one-entity 'all' re-weights the rule-right / rule-wrong strata to their full-set shares).
Arms: Sonnet asked, Haiku asked (no log-probabilities: forced A/B prompt), trained 7B = mean of sft_s0 / sft_s1 (A vs B log-probability under the
three-option prompt), untrained 7B. Intervals: entity clusters resampled (a question counts with the product of its clusters' multiplicities), 2,000 draws.
Output out/frontier_fc_diffs.json (aggregates only, mode 600)."""
import json, os, sys, random
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"
src = open(H + "d43_frontier_paper_baseline.py").read()
sys.argv = [sys.argv[0], "--report"]
exec(src[src.index("import json, os, re"):src.index("def forced(")])           # S, rule, samp, share exactly as in d43 (same rng draws)
calls = {}
for l in open(H + "out/frontier_paper_calls.jsonl"):
    r = json.loads(l); calls[(r["model"], r["id"], r["order"])] = r
def cl(m):
    cs = m["clusters"] if "clusters" in m else [m["cluster"]] + ([m["cluster_b"]] if "cluster_b" in m else [])
    return list(dict.fromkeys(str(c) for c in cs))
OUT = {}
for form, strata in (("W", ("uw_rule_right", "uw_rule_wrong")), ("X", ("ux",))):
    xs = [x for s in strata for x in samp[s]]; st = np.array([s for s in strata for _ in samp[s]]); ids = [x["id"] for x in xs]
    gold = np.array([x["gold"] for x in xs])
    R = {}
    for m, nm in (("claude-sonnet-5-5", "sonnet"), ("claude-haiku-5-5", "haiku")):
        R[nm] = np.array([float({"A": 0, "B": 1}.get(calls[(m, i, 0)]["letter"]) == g) for i, g in zip(ids, gold)])
    for nm, runs in (("sft", ("sft_s0", "sft_s1")), ("base", ("base",)), ("sftforced", ("fc2_sft_s0", "fc2_sft_s1")), ("baseforced", ("fc2_base",))):
        if not all(os.path.exists(H + f"out/{run}.json") for run in runs): continue   # fc2_*: the Qwen runs asked the API models' A/B prompt (x88)
        v = []
        for run in runs:
            d = json.load(open(H + f"out/{run}.json")); s0 = dict(zip(d["ids"], d["s0"]))
            v.append(np.array([float(int(np.argmax(s0[i][:2])) == g) for i, g in zip(ids, gold)]))
        R[nm] = np.mean(v, axis=0)
    CL = [cl(x["meta"]) for x in xs]; U = sorted({c for c_ in CL for c in c_}); ix = {c: k for k, c in enumerate(U)}
    def score(v, w):
        if form == "X": return 100 * np.sum(w * v) / np.sum(w)
        m = {s: np.sum((w * v)[st == s]) / np.sum(w[st == s]) for s in strata}
        return 100 * (share["right"] * m["uw_rule_right"] + share["wrong"] * m["uw_rule_wrong"]) / (share["right"] + share["wrong"])
    one = np.ones(len(xs)); pt = {k: score(v, one) for k, v in R.items()}
    rng = np.random.default_rng(0); draws = {k: [] for k in ("sonnet-sft", "haiku-sft", "sonnet-haiku", "sft-base", "sonnet-sftforced", "sftforced-sft", "sftforced-baseforced") if all(x in R for x in k.split("-"))}
    for _ in range(2000):
        mult = np.bincount(rng.integers(0, len(U), len(U)), minlength=len(U)); w = np.array([np.prod([mult[ix[c]] for c in c_]) for c_ in CL], dtype=float)
        if any(np.sum(w[st == s]) == 0 for s in strata): continue
        sc = {k: score(v, w) for k, v in R.items()}
        for k in draws: a_, b_ = k.split("-"); draws[k].append(sc[a_] - sc[b_])
    OUT[form] = dict(n=len(xs), clusters=len(U), point={k: round(v, 2) for k, v in pt.items()},
                     diff={k: [round(pt[k.split("-")[0]] - pt[k.split("-")[1]], 2), round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2), len(d)] for k, d in draws.items()})
    print(form, OUT[form])
p = H + "out/frontier_fc_diffs.json"; json.dump(OUT, open(p, "w"), indent=1); os.chmod(p, 0o600)
