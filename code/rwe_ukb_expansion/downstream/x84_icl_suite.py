"""In-context baseline for the RWE post-training paper (2026-12-08, review: can the untrained model be prompted instead of trained?).
Writes two variants of the UK Biobank comparison test (core items of ukb_test_within / ukb_test_cross) for d10_eval.py --suite:
  suite_rule.json    system prompt + the answer rule, worded exactly as for the frontier models (d47_frontier_told_rule.RULE)
  suite_ruleex.json  + eight solved UK Biobank training questions of the same family and form (d47_frontier_told_rule.examples, same draw per question)
The user message (question and options) is unchanged, so d10's swapped-order scoring still applies."""
import json, os, re, ast
H = "/path/to/workspace/rwe_ukb_expansion_20261130/downstream/"
src = open(H + "d47_frontier_told_rule.py").read()
ns = {}
for name in ("RULE",):          # take the rule text verbatim from d47 (no re-typing)
    node = [n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == name][0]; ns[name] = ast.literal_eval(node.value)
import random, zlib
TR = [r for r in json.load(open(H + "train/sft_max.json")) if r["cohort"] == "ukb" and r["source_split"] == "train" and r["form"] in ("within", "cross")]
LET = "ABC"
def examples(x, k=8):           # identical to d47_frontier_told_rule.examples
    m = x["meta"]; form = x["set"].split("_")[-1]; pool = sorted([r for r in TR if r["family"] == m["family"] and r["form"] == form], key=lambda r: r["id"])
    ex = random.Random(zlib.crc32(x["id"].encode())).sample(pool, min(k, len(pool)))
    return "\n\nSolved examples (other entities, same kind of question):\n" + "\n\n".join(r["messages"][1]["content"].split("\n\nAnswer")[0] + f"\nAnswer: {LET[r['gold']]}" for r in ex)
assert "def examples(x, k=8):\n    m = x[\"meta\"]; form = x[\"set\"].split(\"_\")[-1]" in src and "random.Random(zlib.crc32(x[\"id\"].encode())).sample(pool, min(k, len(pool)))" in src
S = [x for x in json.load(open(H + "suite.json")) if x["core"] and x["set"] in ("ukb_test_within", "ukb_test_cross")]
for tag, add in (("rule", lambda x: ns["RULE"]), ("ruleex", lambda x: ns["RULE"] + examples(x))):
    out = []
    for x in S:
        y = dict(x); y["messages"] = [{"role": "system", "content": x["messages"][0]["content"] + add(x)}, x["messages"][1]]; out.append(y)
    p = H + f"suite_{tag}.json"; json.dump(out, open(p, "w")); os.chmod(p, 0o600)
    L = [len(y["messages"][0]["content"]) + len(y["messages"][1]["content"]) for y in out]
    print(tag, len(out), "items | prompt chars median", sorted(L)[len(L) // 2], "max", max(L), "| swap", sum(y["swap"] for y in out))
