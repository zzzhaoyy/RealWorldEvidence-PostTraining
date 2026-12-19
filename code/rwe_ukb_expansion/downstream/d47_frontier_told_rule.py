#!/usr/bin/env python3
"""Frontier models TOLD the answer rule (review W2 of the RWE post-training paper, 2026-12-08).
d46 found that Claude Sonnet 5.5 almost never answers 'no clear difference' on the paper's UK Biobank test questions whose cohort answer is exactly that
(1.7-2.3%), where the trained 7B model does (about 80%). A reviewer objected that the frontier model was never told the convention behind the label: the
cohort, the practical margin and the replication rule. This script asks the same 600 questions of d46 (same draw, random.Random(0)) in the asked option order
with two additions to the system prompt, each a separate arm with its own cache:
  rule      the decision rule of the answer key, stated in words (cohort = UK Biobank; pooled over two held-out regions; a difference counts only if it exceeds
            a factor of 1.2 for ratios or 0.08 SD for standardised differences, with |z| >= 3.5, in the same direction in both regions; otherwise 'no clear
            difference').
  rule+ex   the same rule plus 8 solved training questions (UK Biobank training split, same family and form as the test question, drawn with a seed fixed per
            question; entities of training questions only), so the model also sees how often each answer occurs.
Models: claude-sonnet-5-5 and claude-haiku-5-5 (rule), claude-sonnet-5-5 (rule+ex); clean CLI recipe of the command line helper as in d43/d46.
Scored exactly as the 'asked' arms of d46 (three-option answer in the asked order; 'all' re-weights to the share of 'no clear difference' in the full set).
Usage: python d47_frontier_told_rule.py [--workers 8] [--report]  ->  out/frontier_paper3_rule.json (mode 600); calls cached in out/frontier_paper3_rule_calls.jsonl"""
import json, os, re, sys, random, argparse, threading, subprocess, zlib
import frontier_parse as FP
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)) + "/"
sys.path.insert(0, "/path/to/cli_helpers/painpoint"); import q_prompts as QP
ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--report", action="store_true"); a = ap.parse_args()
S = json.load(open(H + "suite.json"))
ALLQ = [x for x in S if x["core"] and x["set"] in ("ukb_test_within", "ukb_test_cross")]; rng = random.Random(0)
samp = {}
for st, cond in (("none", lambda x: x["gold"] == 2), ("dir", lambda x: x["gold"] != 2)):          # identical to d46
    for form in ("ukb_test_within", "ukb_test_cross"):
        samp[f"{st}_{form[9:]}"] = rng.sample(sorted([x for x in ALLQ if cond(x) and x["set"] == form], key=lambda x: x["id"]), 150)
share_none = sum(x["gold"] == 2 for x in ALLQ) / len(ALLQ)
items = {x["id"]: x for s_ in samp.values() for x in s_}
RULE = ("\n\nHow the answer is defined: the questions are about UK Biobank (about 500,000 UK volunteers aged 40-69 at recruitment). Each effect is estimated "
        "separately in two held-out regions of the cohort (disjoint sets of assessment centres). An option is the answer only if the difference between the two effects, pooled over both regions, "
        "is larger than a practical margin (a factor of 1.2 for ratios; 0.08 standard deviations for standardised differences), has |z| >= 3.5, and points the "
        "same way in both regions. If the pooled difference is confidently inside the margin, the answer is 'no clear difference'.")
TR = [r for r in json.load(open(H + "train/sft_max.json")) if r["cohort"] == "ukb" and r["source_split"] == "train" and r["form"] in ("within", "cross")]
LET = "ABC"
def examples(x, k=8):
    m = x["meta"]; form = x["set"].split("_")[-1]; pool = sorted([r for r in TR if r["family"] == m["family"] and r["form"] == form], key=lambda r: r["id"])
    ex = random.Random(zlib.crc32(x["id"].encode())).sample(pool, min(k, len(pool)))
    return "\n\nSolved examples (other entities, same kind of question):\n" + "\n\n".join(r["messages"][1]["content"].split("\n\nAnswer")[0] + f"\nAnswer: {LET[r['gold']]}" for r in ex)
ARMS = [("rule", "claude-sonnet-5-5"), ("rule", "claude-haiku-5-5"), ("rule+ex", "claude-sonnet-5-5")]
CACHE = H + "out/frontier_paper3_rule_calls.jsonl"; lock = threading.Lock(); done = {}
if os.path.exists(CACHE):
    for l in open(CACHE): r = json.loads(l); done[(r["arm"], r["model"], r["id"])] = r
def call(arm, model, x):
    k = (arm, model, x["id"])
    if k in done: return done[k]
    sysp = x["messages"][0]["content"] + RULE + (examples(x) if arm == "rule+ex" else "")
    flags = ["--tools", "", "--system-prompt", sysp, "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands", "--output-format", "json"]
    d = {"result": "", "error": "no attempt"}
    FP.guard()   # 2026-12-12: strict reply parser and a cap on new calls (frontier_parse.py)
    for attempt in range(3):
        try:
            p = subprocess.run([QP.CLI, "-p", "--model", model] + flags + [x["messages"][1]["content"]], capture_output=True, text=True, timeout=300, env=QP.ENV, cwd=QP.CLEAN_CWD)
            d = json.loads(p.stdout); break
        except Exception as e: d = {"result": "", "error": repr(e)[:200]}
    res = d.get("result", "") or ""; mm = FP.parse(res, "ABC", cap=2000); u = d.get("usage", {}) or {}; web = u.get("server_tool_use") or {}
    r = dict(arm=arm, model=model, id=x["id"], letter=mm, cap=2000, reply=res[:2000], used=list((d.get("modelUsage") or {}).keys()),
             web=web.get("web_search_requests", 0) + web.get("web_fetch_requests", 0),
             intok=sum(int(u.get(k, 0) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")), error=d.get("error"))
    with lock:
        with open(CACHE, "a") as f: f.write(json.dumps(r) + "\n")
        os.chmod(CACHE, 0o600); done[k] = r
    return r
jobs = [(arm, m, x) for arm, m in ARMS for x in items.values()]
print(f"{len(items)} questions, {len(jobs)} calls ({sum(1 for j in jobs if (j[0], j[1], j[2]['id']) in done)} cached)", flush=True)
if not a.report:
    with ThreadPoolExecutor(a.workers) as ex: list(ex.map(lambda j: call(*j), jobs))
def summary(right, says_none):
    m = lambda k, v: 100 * sum(v[x["id"]] for x in samp[k]) / len(samp[k])
    o = {k: m(k, right) for k in samp}; o["none"] = (o["none_within"] + o["none_cross"]) / 2; o["dir"] = (o["dir_within"] + o["dir_cross"]) / 2
    o["all"] = share_none * o["none"] + (1 - share_none) * o["dir"]; o["says_none_on_dir"] = (m("dir_within", says_none) + m("dir_cross", says_none)) / 2
    o["says_none_all"] = share_none * (m("none_within", says_none) + m("none_cross", says_none)) / 2 + (1 - share_none) * o["says_none_on_dir"]; return o
J = dict(n={k: len(v) for k, v in samp.items()}, share_none=share_none, arms={})
for arm, m in ARMS:
    A = {i: {"A": 0, "B": 1, "C": 2}.get(done[(arm, m, i)]["letter"]) if (arm, m, i) in done else "missing" for i in items}
    if any(v == "missing" for v in A.values()): print(arm, m, "incomplete"); continue
    J["arms"][f"{m} {arm}"] = summary({i: float(A[i] == x["gold"]) for i, x in items.items()}, {i: float(A[i] == 2) for i in items})
calls = list(done.values())
J["clean"] = dict(calls=len(calls), web=sum(r["web"] for r in calls), intok_max=max([r["intok"] for r in calls] or [0]), unparsed=sum(r["letter"] is None for r in calls),
                  models_used=sorted({u for r in calls for u in r["used"]}))
p = H + "out/frontier_paper3_rule.json"; json.dump(J, open(p, "w"), indent=1); os.chmod(p, 0o600)
print("clean:", J["clean"])
print(f"{'arm':36s}{'all':>7s}{'none':>7s}{'dir':>7s}{'says none on dir':>18s}{'says none (all)':>17s}")
for k, o in J["arms"].items(): print(f"{k:36s}{o['all']:7.1f}{o['none']:7.1f}{o['dir']:7.1f}{o['says_none_on_dir']:18.1f}{o['says_none_all']:17.1f}")
