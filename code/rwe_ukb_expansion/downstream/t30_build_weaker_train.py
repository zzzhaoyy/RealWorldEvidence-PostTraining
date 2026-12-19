#!/usr/bin/env python3
"""Training with both wordings (2026-12-03). s11_weaker_report.py showed that after SFT the model almost never changes its answer when the test question is
reversed ('which is WEAKER / closer to no effect'): flips 8.2% (UKB one-entity) against 43.7% untrained, weaker-wording accuracy 14.5 against 47.2. Training
only ever asks for the STRONGER effect, so 'pick the stronger-looking option' and 'answer the question' cannot be told apart in training.
This builds the same 9,592 training questions of data/sft_joint.json (same order, same rows) with a random half (seed 0) asked the other way round, using the
closed rule list of s10_build_weaker.py (one rule per wording; every training row must match exactly one rule). The verified answer swaps A <-> B; 'no clear
difference' stays C. Nothing else changes, so the run with the same seed differs from sft_s0 only in the wording of half of the questions.
Output: train/sft_W50.json"""
import json, random, copy, hashlib, collections
H = "/path/to/workspace/rwe_ukb_expansion_20261130/downstream/"
src = open(H + "s10_build_weaker.py").read(); ns = {}; exec(src[src.index("RULES = ["):src.index("S = json.load")], ns); RULES = ns["RULES"]
S = json.load(open(H + "../data/sft_joint.json")); rng = random.Random(0); flip = set(rng.sample(range(len(S)), len(S) // 2)); OUT = []; c = collections.Counter()
for k, x in enumerate(S):
    y = copy.deepcopy(x)
    if k in flip:
        u = x["messages"][1]["content"]; stem, rest = u.split("\n\nOptions:", 1); hits = [i for i, (o, n) in enumerate(RULES) if o in stem]
        assert len(hits) == 1, (x["id"], hits); o, n = RULES[hits[0]]
        a = x["messages"][-1]["content"]; assert a in ("A", "B", "C"), a
        y["messages"][1]["content"] = stem.replace(o, n) + "\n\nOptions:" + rest; y["messages"][-1]["content"] = {"A": "B", "B": "A", "C": "C"}[a]
        y["gold"] = {0: 1, 1: 0, 2: 2}[x["gold"]]; y["id"] = x["id"] + "|weak"; y["wording"] = "weaker"
        y["messages_sha256"] = hashlib.sha256(json.dumps(y["messages"], sort_keys=True).encode()).hexdigest(); c["weaker", y["messages"][-1]["content"]] += 1
    else: y["wording"] = "stronger"; c["stronger", y["messages"][-1]["content"]] += 1
    OUT.append(y)
assert len(OUT) == len(S) and sum(y["wording"] == "weaker" for y in OUT) == len(S) // 2
json.dump(OUT, open(H + "train/sft_W50.json", "w")); print(len(OUT), "rows;", dict(sorted(c.items())))
print(next(y for y in OUT if y["wording"] == "weaker")["messages"][1]["content"][:700])
