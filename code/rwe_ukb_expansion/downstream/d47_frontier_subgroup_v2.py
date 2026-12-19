#!/usr/bin/env python3
"""v2 (2026-12-04): the same run on the eight further modifiers (statin, blood-pressure medication, prior ASCVD, CKD, hypertension, hs-CRP, coronary polygenic score, APOE e4;
CVD_ModelBased/discovery/out/subgroup_v2/questions.json, test split, 872 questions). Strata: lower-risk group = the second group of each pair (no statin, no BP medication, ...).
Copied from d45_frontier_subgroup_full.py; only the paths and the group names differ.

Frontier LLMs on ALL effect-modification test questions, including those whose answer is 'no clear difference' (2026-12-04; request: effect-modification
questions are very important). Question: do frontier models over-claim effect modification (pick a group when the cohort shows no clear difference)?

Models: claude-sonnet-5-5, claude-haiku-5-5 (no Opus), clean CLI recipe of the command line helper; same expert system prompt and three-option question as the
Qwen models (subgroup/subenv.prompt). Asked in both orders of the two groups; the letter is the first standalone A/B/C; the swapped answer is mapped back.
Questions: every test-split effect-modification question (CVD_ModelBased/discovery/out/subgroup/questions.json, split == 'test'; 587).
Strata (rule-defined): 'none' = answer is no clear difference; 'with' = the lower-risk group (women, under 60, non-smokers, no obesity, no diabetes) is
stronger; 'against' = the higher-risk group is stronger. References: commonest answer, the modifier rule (always the lower-risk group), and the Qwen runs of
subgroup/s30_eval.py (order_<run>__test.json, position-free answer 'pred_free' and both orders).
Usage: python d47_frontier_subgroup_v2.py [--workers 8] [--report]  ->  out/frontier_subgroup_full.json (mode 600); calls cached in out/frontier_sub_calls.jsonl"""
import json, os, re, sys, argparse, threading, subprocess, collections
import frontier_parse as FP
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"
sys.path.insert(0, D); sys.path.insert(0, D + "subgroup"); os.environ["SUB_SET"] = "v2"; import subenv as SUB
sys.path.insert(0, "/path/to/cli_helpers/painpoint"); import q_prompts as QP
ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--models", default="claude-sonnet-5-5,claude-haiku-5-5"); ap.add_argument("--report", action="store_true"); a = ap.parse_args()
MODELS = a.models.split(",")
Q = sorted([q for q in json.load(open(D + "out/subgroup_v2/questions.json")) if q["split"] == "test"], key=lambda q: q["qid"])
LOW = {"people not taking a statin at baseline", "people not taking blood-pressure medication at baseline", "people without atherosclerotic cardiovascular disease at baseline",
       "people without chronic kidney disease at baseline", "people without hypertension on record", "people with hs-CRP below 2 mg/L", "people in the lower two thirds of that score",
       "non-carriers of the APOE epsilon-4 allele"}
def stratum(q): return "none" if q["gold"] == 2 else ("with" if q["options"][q["gold"]] in LOW else "against")
def swapped(msgs):
    u = msgs[1]["content"]; m = re.search(r"\nA\. (.*)\nB\. (.*)\nC\. ", u); assert m, u
    return [msgs[0], {"role": "user", "content": u[:m.start()] + f"\nA. {m.group(2)}\nB. {m.group(1)}\nC. " + u[m.end():]}]
CACHE = H + "out/frontier_sub2_calls.jsonl"; lock = threading.Lock(); done = {}
for f in (CACHE,):          # reuse the identical calls of d41 (same prompt, same models)
    if os.path.exists(f):
        for l in open(f):
            r = json.loads(l)
            if r["id"].startswith("sub|"): done[(r["model"], r["id"][4:], r["order"])] = r
def call(model, q, order):
    k = (model, q["qid"], order)
    if k in done: return done[k]
    msgs = SUB.prompt(q); msgs = msgs if order == 0 else swapped(msgs)
    flags = ["--tools", "", "--system-prompt", msgs[0]["content"], "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands", "--output-format", "json"]
    d = {"result": "", "error": "no attempt"}
    FP.guard()   # 2026-12-12: strict reply parser and a cap on new calls (frontier_parse.py)
    for attempt in range(3):
        try:
            p = subprocess.run([QP.CLI, "-p", "--model", model] + flags + [msgs[1]["content"]], capture_output=True, text=True, timeout=300, env=QP.ENV, cwd=QP.CLEAN_CWD)
            d = json.loads(p.stdout); break
        except Exception as e: d = {"result": "", "error": repr(e)[:200]}
    res = d.get("result", "") or ""; mm = FP.parse(res, "ABC", cap=2000); u = d.get("usage", {}) or {}; web = u.get("server_tool_use") or {}
    r = dict(model=model, id="sub|" + q["qid"], order=order, letter=mm, cap=2000, reply=res[:2000], used=list((d.get("modelUsage") or {}).keys()),
             web=web.get("web_search_requests", 0) + web.get("web_fetch_requests", 0),
             intok=sum(int(u.get(k, 0) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")), error=d.get("error"))
    with lock:
        with open(CACHE, "a") as f: f.write(json.dumps(r) + "\n")
        os.chmod(CACHE, 0o600); done[k] = r
    return r
jobs = [(m, q, o) for m in MODELS for q in Q for o in (0, 1)]
print(f"{len(Q)} questions, {len(jobs)} calls ({sum(1 for j in jobs if (j[0], j[1]['qid'], j[2]) in done)} cached)", flush=True)
if not a.report:
    with ThreadPoolExecutor(a.workers) as ex: list(ex.map(lambda j: call(*j), jobs))
def fr(m, q):
    r0, r1 = done[(m, q["qid"], 0)], done[(m, q["qid"], 1)]
    return {"A": 0, "B": 1, "C": 2}.get(r0["letter"]), {"A": 1, "B": 0, "C": 2}.get(r1["letter"])
ST = ("none", "with", "against"); n = collections.Counter(stratum(q) for q in Q)
def summ(right, said_none=None):
    """right: qid -> correctness in [0, 1]; per stratum and over all questions"""
    o = {s: 100 * sum(right[q["qid"]] for q in Q if stratum(q) == s) / n[s] for s in ST}; o["all"] = 100 * sum(right[q["qid"]] for q in Q) / len(Q)
    if said_none is not None: o["says_none_on_directional"] = 100 * sum(said_none[q["qid"]] for q in Q if q["gold"] != 2) / (len(Q) - n["none"])
    return o
J = dict(n=dict(n), arms={}, clean={})
J["arms"]["commonest answer (no clear difference)"] = summ({q["qid"]: float(q["gold"] == 2) for q in Q})
J["arms"]["always the lower-risk group"] = summ({q["qid"]: float(q["gold"] != 2 and q["options"][q["gold"]] in LOW) for q in Q})
for m in MODELS:
    if not all((m, q["qid"], o) in done for q in Q for o in (0, 1)): print(m, "incomplete"); continue
    A = {q["qid"]: fr(m, q) for q in Q}
    J["arms"][f"{m} asked"] = summ({k: float(v[0] == g) for k, v, g in ((q["qid"], A[q["qid"]], q["gold"]) for q in Q)}, {k: float(v[0] == 2) for k, v in A.items()})
    J["arms"][f"{m} both orders"] = summ({k: float(v[0] == g and v[1] == g) for k, v, g in ((q["qid"], A[q["qid"]], q["gold"]) for q in Q)}, {k: float(v[0] == 2 and v[1] == 2) for k, v in A.items()})
for run in ("base", "sft_none", "sft_sub", "sft_plus"):
    f = D + f"out/subgroup_v2/order_{run}__test.json"
    if not os.path.exists(f): continue
    R = json.load(open(f)); P = {qid: (R["pred_orig"][i], R["pred_swap"][i], R["pred_free"][i]) for i, qid in enumerate(R["qids"])}
    if not all(q["qid"] in P for q in Q): continue
    J["arms"][f"Qwen {run} position-free"] = summ({q["qid"]: float(P[q["qid"]][2] == q["gold"]) for q in Q}, {q["qid"]: float(P[q["qid"]][2] == 2) for q in Q})
    J["arms"][f"Qwen {run} both orders"] = summ({q["qid"]: float(P[q["qid"]][0] == q["gold"] and P[q["qid"]][1] == q["gold"]) for q in Q})
calls = [done[(m, q["qid"], o)] for m in MODELS for q in Q for o in (0, 1) if (m, q["qid"], o) in done]
J["clean"] = dict(calls=len(calls), web=sum(r["web"] for r in calls), intok_max=max([r["intok"] for r in calls] or [0]), unparsed=sum(r["letter"] is None for r in calls))
p = H + "out/frontier_subgroup_v2.json"; json.dump(J, open(p, "w"), indent=1); os.chmod(p, 0o600)
print("clean:", J["clean"], "| questions per stratum:", dict(n))
print(f"{'arm':44s}{'all':>7s}{'none':>7s}{'with':>7s}{'against':>9s}{'says none (dir.)':>18s}")
for k, s in J["arms"].items(): print(f"{k:44s}{s['all']:7.1f}{s['none']:7.1f}{s['with']:7.1f}{s['against']:9.1f}" + (f"{s['says_none_on_directional']:18.1f}" if "says_none_on_directional" in s else ""))
