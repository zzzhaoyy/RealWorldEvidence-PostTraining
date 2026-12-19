#!/usr/bin/env python3
"""Replication-verified discovery — a prior without a language model: the frequency of each held-out conclusion among decided RANDOM claims of the same shape
(form, estimate type, and for contrasts the dimension that differs), counted on the TRAINING problems only (dv_baseline pool, dv_pool_judge verdicts), with add-one smoothing.
It knows the measurement (thresholds, typical effect sizes of each estimate type in this cohort) and nothing about the particular entity. For contrasts the labels A/B are symmetrised."""
import os, sys, json, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dv_env as E, dv_spec as S
def key(c): return (c["form"], S.ests(c)[0]["type"], (S.dims(c) or [""])[0] if c["form"] == "contrast" else "effect")
def table(seed=0, split="train"):
    pool = json.load(open(E.OUT + f"baseline/pool_s{seed}.json")); V = json.load(open(E.OUT + f"judge_req/pool_s{seed}.verdicts.json")); tr = set(E.PIDS[split]); cnt = collections.defaultdict(lambda: [1.0, 1.0, 1.0])
    for x in pool:
        if x["pid"] not in tr: continue
        for c in x["claims"]:
            v = V.get(c["family"])
            if v in (0, 1, 2): cnt[key(c["claim"])][v] += 1
    out = {}
    for k, n in cnt.items():
        if k[0] == "contrast": m = (n[0] + n[1]) / 2; n = [m, m, n[2]]
        out[k] = [x / sum(n) for x in n]
    return out
def prior(claims, seed=0):
    T = table(seed); return {f: T.get(key(c), [1 / 3, 1 / 3, 1 / 3]) for f, c in claims.items()}
if __name__ == "__main__":
    for k, p in sorted(table().items()): print(k, [round(x, 2) for x in p])
