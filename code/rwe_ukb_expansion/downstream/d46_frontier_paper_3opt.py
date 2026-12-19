#!/usr/bin/env python3
"""THREE-OPTION version of d43 (2026-12-04): do frontier models over-claim differences on the paper's own UK Biobank test questions, as they do on the
effect-modification questions (d45: Sonnet says 'no clear difference' on 2% of the questions whose answer it is)? Same clean CLI recipe, Sonnet + Haiku,
the unchanged three-option question (A, B, C = no clear difference) exactly as the Qwen models get it, both orders of A and B.
Questions (random.Random(0)): 300 whose answer is 'no clear difference' and 300 directional, each split evenly between one-entity and two-entity forms;
'all' re-weights the two strata to their shares in the full UKB test set. References: always 'no clear difference', and the Qwen runs' position-free
three-option answers ('pred' of out/<run>.json).
(d43 docstring follows, for the shared machinery.)
Frontier closed-book baseline on the paper's own UK Biobank test questions (2026-12-04; request: no need to use Opus for everything - use Qwen + Sonnet + Haiku).

Models: claude-sonnet-5-5 and claude-haiku-5-5 (no Opus), through the CLEAN CLI recipe of the command line helper (cwd outside any repo, auto-memory and CLAUDE.md
off, no tools / settings / MCP / slash commands, JSON output). System prompt = the suite's expert prompt.
Forced choice as in the paper's main table: the Qwen models are scored by their log-probabilities of A vs B under the three-option prompt; an API model gives no
log-probabilities, so it gets the same question with the 'C. no clear difference' line removed and 'Answer (A or B):' (stated in every report). Each question is
asked in both orders of A and B; the letter is the first standalone A/B of the reply (anything else counts as wrong and is counted).
Questions (directional UK Biobank test questions of the paper, core subset; entities withheld from training), drawn with random.Random(0):
  one-entity (two targets): 150 where the entity-blind target rule (d24_rule_split.rule) is right + 150 where it is wrong; the 'all' accuracy re-weights the two
             strata to their shares in the full set. Plus every question of the 83 mixed (family, target-pair) groups for the pair-balanced score of d25.
  two-entity (one target): 250 at random, plus every question of 30 of the 119 mixed (family, entity-pair) groups.
References on the same questions: the target rule (one-entity), chance 50, and the Qwen runs of out/<run>.json (asked-order forced choice from s0).
Usage: python d43_frontier_paper_baseline.py [--workers 8]  ->  out/frontier_paper.json (mode 600); raw calls cached in out/frontier_paper_calls.jsonl (mode 600)"""
import json, os, re, sys, random, argparse, threading, subprocess, collections
import frontier_parse as FP
from concurrent.futures import ThreadPoolExecutor
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"
sys.path.insert(0, "/path/to/cli_helpers/painpoint"); import q_prompts as QP
ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--models", default="claude-sonnet-5-5,claude-haiku-5-5"); ap.add_argument("--report", action="store_true"); a = ap.parse_args()
MODELS = a.models.split(",")
src = open(H + "d24_rule_split.py").read(); exec(src[src.index("import json"):src.index("Q = {k:")])   # S, TYP, rule() exactly as in d24
src = open(H + "d25_within_pair.py").read(); NS = {}; exec(src[src.index("import json"):src.index("BLIND =")].replace('H = os.path.dirname(os.path.abspath(__file__)) + "/"', f'H = "{H}"'), NS)   # key, win, DATA
ALLQ = [x for x in S if x["core"] and x["set"] in ("ukb_test_within", "ukb_test_cross")]; rng = random.Random(0)
samp = {}
for st, cond in (("none", lambda x: x["gold"] == 2), ("dir", lambda x: x["gold"] != 2)):
    for form in ("ukb_test_within", "ukb_test_cross"):
        samp[f"{st}_{form[9:]}"] = rng.sample(sorted([x for x in ALLQ if cond(x) and x["set"] == form], key=lambda x: x["id"]), 150)
share_none = sum(x["gold"] == 2 for x in ALLQ) / len(ALLQ)
items = {x["id"]: x for s_ in samp.values() for x in s_}
def three(msgs, swap):
    if not swap: return msgs
    u = msgs[1]["content"]; m = re.search(r"\nA\. (.*)\nB\. (.*)\nC\. ", u); assert m, u
    return [msgs[0], {"role": "user", "content": u[:m.start()] + f"\nA. {m.group(2)}\nB. {m.group(1)}\nC. " + u[m.end():]}]
CACHE = H + "out/frontier_paper3_calls.jsonl"; lock = threading.Lock(); done = {}
if os.path.exists(CACHE):
    for l in open(CACHE): r = json.loads(l); done[(r["model"], r["id"], r["order"])] = r
def call(model, x, order):
    k = (model, x["id"], order)
    if k in done: return done[k]
    msgs = three(x["messages"], order == 1)
    flags = ["--tools", "", "--system-prompt", msgs[0]["content"], "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands", "--output-format", "json"]
    d = {"result": "", "error": "no attempt"}
    FP.guard()   # 2026-12-12: strict reply parser and a cap on new calls (frontier_parse.py)
    for attempt in range(3):
        try:
            p = subprocess.run([QP.CLI, "-p", "--model", model] + flags + [msgs[1]["content"]], capture_output=True, text=True, timeout=300, env=QP.ENV, cwd=QP.CLEAN_CWD)
            d = json.loads(p.stdout); break
        except Exception as e: d = {"result": "", "error": repr(e)[:200]}
    res = d.get("result", "") or ""; mm = FP.parse(res, "ABC", cap=2000); u = d.get("usage", {}) or {}; web = u.get("server_tool_use") or {}
    r = dict(model=model, id=x["id"], order=order, letter=mm, cap=2000, reply=res[:2000], used=list((d.get("modelUsage") or {}).keys()),
             web=web.get("web_search_requests", 0) + web.get("web_fetch_requests", 0),
             intok=sum(int(u.get(k, 0) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")), error=d.get("error"))
    with lock:
        with open(CACHE, "a") as f: f.write(json.dumps(r) + "\n")
        os.chmod(CACHE, 0o600); done[k] = r
    return r
jobs = [(m, x, o) for m in MODELS for x in items.values() for o in (0, 1)]
print(f"{len(items)} questions, {len(jobs)} calls ({sum(1 for j in jobs if (j[0], j[1]['id'], j[2]) in done)} cached)", flush=True)
if not a.report:
    with ThreadPoolExecutor(a.workers) as ex: list(ex.map(lambda j: call(*j), jobs))
def fr(model, x):
    r0, r1 = done.get((model, x["id"], 0)), done.get((model, x["id"], 1))
    if r0 is None or r1 is None: return None
    return {"A": 0, "B": 1, "C": 2}.get(r0["letter"]), {"A": 1, "B": 0, "C": 2}.get(r1["letter"])
def summary(right, says_none):
    m = lambda k, v: 100 * sum(v[x["id"]] for x in samp[k]) / len(samp[k])
    o = {k: m(k, right) for k in samp}; o["none"] = (o["none_within"] + o["none_cross"]) / 2; o["dir"] = (o["dir_within"] + o["dir_cross"]) / 2
    o["all"] = share_none * o["none"] + (1 - share_none) * o["dir"]; o["says_none_on_dir"] = (m("dir_within", says_none) + m("dir_cross", says_none)) / 2; return o
J = dict(n={k: len(v) for k, v in samp.items()}, share_none=share_none, arms={})
J["arms"]["always 'no clear difference'"] = summary({i: float(x["gold"] == 2) for i, x in items.items()}, {i: 1.0 for i in items})
for m in MODELS:
    A = {i: fr(m, x) for i, x in items.items()}
    if any(v is None for v in A.values()): print(m, "incomplete"); continue
    J["arms"][f"{m} asked"] = summary({i: float(A[i][0] == x["gold"]) for i, x in items.items()}, {i: float(A[i][0] == 2) for i in items})
    J["arms"][f"{m} both orders"] = summary({i: float(A[i][0] == x["gold"] and A[i][1] == x["gold"]) for i, x in items.items()}, {i: float(A[i][0] == 2 and A[i][1] == 2) for i in items})
for run in ("base", "base14", "base_q3", "sft_s0", "sft_s1", "sft14", "sft_q3", "aou2_joint_s0", "aou2_joint_s1", "aou2_joint_s2"):
    if os.path.exists(H + f"out/{run}.json"):
        d = json.load(open(H + f"out/{run}.json")); p = dict(zip(d["ids"], d["pred"]))
        if all(i in p for i in items): J["arms"][run] = summary({i: float(p[i] == x["gold"]) for i, x in items.items()}, {i: float(p[i] == 2) for i in items})
calls = [done[(m, i, o)] for m in MODELS for i in items for o in (0, 1) if (m, i, o) in done]
J["clean"] = dict(calls=len(calls), web=sum(r["web"] for r in calls), intok_max=max([r["intok"] for r in calls] or [0]), unparsed=sum(r["letter"] is None for r in calls))
p = H + "out/frontier_paper3.json"; json.dump(J, open(p, "w"), indent=1); os.chmod(p, 0o600)
print("clean:", J["clean"], "| share of 'no clear difference' in the full UKB test set:", round(share_none, 3))
print(f"{'arm':36s}{'all':>7s}{'none':>7s}{'dir':>7s}{'none 1e':>9s}{'none 2e':>9s}{'dir 1e':>8s}{'dir 2e':>8s}{'says none on dir':>18s}")
for k, o in J["arms"].items(): print(f"{k:36s}{o['all']:7.1f}{o['none']:7.1f}{o['dir']:7.1f}{o['none_within']:9.1f}{o['none_cross']:9.1f}{o['dir_within']:8.1f}{o['dir_cross']:8.1f}{o['says_none_on_dir']:18.1f}")
