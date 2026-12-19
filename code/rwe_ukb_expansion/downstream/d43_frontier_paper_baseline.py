#!/usr/bin/env python3
"""Frontier closed-book baseline on the paper's own UK Biobank test questions (2026-12-04; request: no need to use Opus for everything - use Qwen + Sonnet + Haiku).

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
UW = [x for x in S if x["core"] and x["set"] == "ukb_test_within" and x["gold"] != 2]; UX = [x for x in S if x["core"] and x["set"] == "ukb_test_cross" and x["gold"] != 2]
rng = random.Random(0)
RR = sorted([x for x in UW if rule(x) == 1.0], key=lambda x: x["id"]); RW = sorted([x for x in UW if rule(x) == 0.0], key=lambda x: x["id"])
samp = {"uw_rule_right": rng.sample(RR, 150), "uw_rule_wrong": rng.sample(RW, 150), "ux": rng.sample(sorted(UX, key=lambda x: x["id"]), 250)}
share = dict(right=len(RR) / len(UW), wrong=len(RW) / len(UW), tie=1 - (len(RR) + len(RW)) / len(UW))
GW = NS["DATA"]["UKB one-entity"]; GX = NS["DATA"]["UKB two-entity"]
pairsX = rng.sample(sorted(GX["G"]), 30)
samp["uw_pairs"] = [GW["Q"][i] for k in sorted(GW["G"]) for g in GW["G"][k] for i in g]
samp["ux_pairs"] = [GX["Q"][i] for k in pairsX for g in GX["G"][k] for i in g]
items = {x["id"]: x for s in samp.values() for x in s}
def forced(msgs, swap):
    u = msgs[1]["content"]; m = re.search(r"\nA\. (.*)\nB\. (.*)\nC\. no clear difference\n\nAnswer \(A, B or C\):$", u); assert m, u
    a_, b_ = (m.group(2), m.group(1)) if swap else (m.group(1), m.group(2))
    return [msgs[0], {"role": "user", "content": u[:m.start()] + f"\nA. {a_}\nB. {b_}\n\nAnswer (A or B):"}]
CACHE = H + "out/frontier_paper_calls.jsonl"; lock = threading.Lock(); done = {}
if os.path.exists(CACHE):
    for l in open(CACHE): r = json.loads(l); done[(r["model"], r["id"], r["order"])] = r
def call(model, x, order):
    k = (model, x["id"], order)
    if k in done: return done[k]
    msgs = forced(x["messages"], order == 1)
    flags = ["--tools", "", "--system-prompt", msgs[0]["content"], "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands", "--output-format", "json"]
    d = {"result": "", "error": "no attempt"}
    FP.guard()   # 2026-12-12: strict reply parser and a cap on new calls (frontier_parse.py)
    for attempt in range(3):
        try:
            p = subprocess.run([QP.CLI, "-p", "--model", model] + flags + [msgs[1]["content"]], capture_output=True, text=True, timeout=300, env=QP.ENV, cwd=QP.CLEAN_CWD)
            d = json.loads(p.stdout); break
        except Exception as e: d = {"result": "", "error": repr(e)[:200]}
    res = d.get("result", "") or ""; mm = FP.parse(res, "AB", cap=2000); u = d.get("usage", {}) or {}; web = u.get("server_tool_use") or {}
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
    """(right in asked order, mean over the two orders) for one frontier model; the swapped letter is mapped back"""
    r0, r1 = done.get((model, x["id"], 0)), done.get((model, x["id"], 1))
    if r0 is None or r1 is None: return None
    a0 = {"A": 0, "B": 1}.get(r0["letter"]); a1 = {"A": 1, "B": 0}.get(r1["letter"])
    return float(a0 == x["gold"]), (float(a0 == x["gold"]) + float(a1 == x["gold"])) / 2
QW = {}
for run in ("base", "base14", "base_q3", "sft_s0", "sft_s1", "sft14", "sft_q3", "aou2_joint_s0", "aou2_joint_s1", "aou2_joint_s2"):
    if os.path.exists(H + f"out/{run}.json"):
        d = json.load(open(H + f"out/{run}.json")); s = dict(zip(d["ids"], d["s0"]))
        if all(i in s for i in items): QW[run] = {i: float(int(np.argmax(s[i][:2])) == items[i]["gold"]) for i in items}
def bal(v, G, Q):   # d25 pair-balanced score on the given groups: v maps question id -> correctness
    num = den = 0.0
    for k in G:
        a_, b_ = G[k]; sa = np.mean([v[Q[i]["id"]] for i in a_]); sb = np.mean([v[Q[i]["id"]] for i in b_]); n = min(len(a_), len(b_)); num += n * (sa + sb) / 2; den += n
    return 100 * num / den
def summary(v):
    m = lambda s: 100 * float(np.mean([v[x["id"]] for x in samp[s]]))
    rr, rw = m("uw_rule_right"), m("uw_rule_wrong")
    return dict(uw_all=(share["right"] * rr + share["wrong"] * rw) / (share["right"] + share["wrong"]), uw_rule_right=rr, uw_rule_wrong=rw, ux=m("ux"),
                pairs_uw=bal(v, GW["G"], GW["Q"]), pairs_ux=bal(v, {k: GX["G"][k] for k in pairsX}, GX["Q"]))
J = dict(n={k: len(v) for k, v in samp.items()}, share=share, pairs=dict(uw=len(GW["G"]), ux=len(pairsX)), arms={}, clean={})
J["arms"]["target rule"] = summary({i: rule(x) for i, x in items.items()}); J["arms"]["target rule"].update(ux=None, pairs_ux=None)   # no target rule with two entities: chance 50
for m in MODELS:
    rs = {i: fr(m, x) for i, x in items.items()}
    if any(v is None for v in rs.values()): print(m, "incomplete:", sum(v is None for v in rs.values()), "questions missing"); continue
    J["arms"][f"{m} asked"] = summary({i: v[0] for i, v in rs.items()}); J["arms"][f"{m} both orders"] = summary({i: v[1] for i, v in rs.items()})
for run, v in QW.items(): J["arms"][run] = summary(v)
calls = [done[(m, i, o)] for m in MODELS for i in items for o in (0, 1) if (m, i, o) in done]
J["clean"] = dict(calls=len(calls), web=sum(r["web"] for r in calls), intok_max=max([r["intok"] for r in calls] or [0]), unparsed=sum(r["letter"] is None for r in calls),
                  models_used=sorted({u for r in calls for u in r["used"]}))
p = H + "out/frontier_paper.json"; json.dump(J, open(p, "w"), indent=1); os.chmod(p, 0o600)
print("clean:", J["clean"]); print("n:", J["n"], "share of rule right / wrong / tie in the full one-entity set:", {k: round(v, 3) for k, v in share.items()})
print(f"{'arm':34s}{'1-ent all':>10s}{'rule ok':>9s}{'rule wrong':>11s}{'2-ent':>8s}{'pairs 1e':>9s}{'pairs 2e':>9s}")
def f_(v, w): return f"{v:{w}.1f}" if v is not None else f"{'chance 50':>{w}s}"
for k, s in J["arms"].items(): print(f"{k:34s}{s['uw_all']:10.1f}{s['uw_rule_right']:9.1f}{s['uw_rule_wrong']:11.1f}{f_(s['ux'], 8)}{s['pairs_uw']:9.1f}{f_(s['pairs_ux'], 9)}")
