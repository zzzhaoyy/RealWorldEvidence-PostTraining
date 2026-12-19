#!/usr/bin/env python3
"""Frontier LLMs on the cohort questions, closed-book (2026-12-04, request: besides Qwen, can you give examples from Opus, Haiku ..., and "questions like
APOE -> dementia, stronger in smokers or in non-smokers, are good - why not use those").

Models: claude-opus-5-5, claude-sonnet-5-5, claude-haiku-5-5 through the CLEAN CLI recipe of the command line helper (cwd outside any repo, auto-memory and
CLAUDE.md off, no tools / settings / MCP / slash commands, JSON output); the system prompt is the same expert prompt the Qwen models get, the user message is the
same multiple-choice text (A, B, C = no clear difference). Every question is asked in both orders of A and B; the letter is the first standalone A/B/C of the
reply. Input tokens, model ids and web requests are stored per call (a clean call has no web request and ~1k input tokens).
Question sets (rule-defined; 'rate' sets give accuracies with their references, 'cand' sets are example candidates):
  rate_sub     40 test-split effect-modification questions with a directional answer, random.Random(0)    reference: modifier rule (the lower-risk group is stronger)
  rate_target  every UK Biobank test G2B / G2D question with a directional answer whose variant lies in HMGCR or LPA (drug-target genes)
  rate_drug    40 UK Biobank test R2B questions with a directional answer, random.Random(0)
  rate_sub_against  every directional effect-modification question (all splits) whose answer is the HIGHER-risk group (men, 60+, smokers, obesity,
               diabetes), i.e. against the rule; rate_sub_with  60 that follow the rule, random.Random(1). Untrained Qwen2.5-7B answers (subgroup/s30_eval.py,
               order_base__<split>.json; asked order and swapped order mapped back) are added for the subgroup sets; base / base14 / base_q3 for suite questions.
  cand_apoe    the four APOE rs429358 -> dementia effect-modification questions (sex, age, smoking, diabetes; genetics form; training-split entity: fine for
               untrained and frontier models, but not a test question for our trained model)
  cand_d40     the 19 questions of d40_motivation_examples.py that all three untrained Qwen models miss
Answers are aggregates of the gated effect table (pooled H1 + H2), never individual records. Raw calls are cached in out/frontier_calls.jsonl (mode 600).
Usage: python d41_frontier_examples.py [--workers 8]  ->  out/frontier_examples.json (mode 600), prints the report"""
import json, os, re, sys, random, argparse, threading, subprocess, collections
import frontier_parse as FP
from concurrent.futures import ThreadPoolExecutor
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"
sys.path.insert(0, D); sys.path.insert(0, D + "subgroup"); import subenv as SUB
sys.path.insert(0, "/path/to/cli_helpers/painpoint"); import q_prompts as QP   # CLI path, clean cwd, env (no call() reuse: its system prompt is fixed)
ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--models", default="claude-opus-5-5,claude-sonnet-5-5,claude-haiku-5-5"); a = ap.parse_args()
MODELS = a.models.split(","); SYS = None
SUITE = json.load(open(H + "suite.json")); BYID = {x["id"]: x for x in SUITE}
GENE = json.load(open(D + "out/rl/gene.json")); T2 = json.load(open(D + "out/rl/table2.json"))
SUBQ = {q["qid"]: q for q in json.load(open(D + "out/subgroup/questions.json"))}
def item_suite(x): return dict(id=x["id"], messages=x["messages"], gold=x["gold"])
def item_sub(q): return dict(id="sub|" + q["qid"], messages=SUB.prompt(q), gold=q["gold"])
sets = {}
sub_test = sorted([q for q in SUBQ.values() if q["split"] == "test" and q["gold"] in (0, 1)], key=lambda q: q["qid"]); sets["rate_sub"] = [item_sub(q) for q in random.Random(0).sample(sub_test, 40)]
def genes_of(x):
    m = x["meta"]; ps = [m["pid"], m.get("pid_b")] if "pid_b" in m else [m["pid"]]
    return {GENE.get(T2[p]["entity"]) for p in ps if p in T2}
ukb = [x for x in SUITE if x["set"] in ("ukb_test_within", "ukb_test_cross") and x["gold"] != 2]
sets["rate_target"] = [item_suite(x) for x in ukb if x["meta"]["family"] in ("G2B", "G2D") and genes_of(x) & {"HMGCR", "LPA"}]
sets["rate_drug"] = [item_suite(x) for x in random.Random(0).sample(sorted([x for x in ukb if x["meta"]["family"] == "R2B"], key=lambda x: x["id"]), 40)]
HIGH = {"men", "people aged 60 or older at baseline", "current smokers", "people with obesity (BMI of 30 or more)", "people with diabetes at baseline"}   # the higher-risk group of each pair
subdir = sorted([q for q in SUBQ.values() if q["gold"] in (0, 1)], key=lambda q: q["qid"])
sets["rate_sub_against"] = [item_sub(q) for q in subdir if q["options"][q["gold"]] in HIGH]   # every directional question whose answer goes AGAINST the rule (all splits)
sets["rate_sub_with"] = [item_sub(q) for q in random.Random(1).sample([q for q in subdir if q["options"][q["gold"]] not in HIGH], 60)]   # 60 that follow it
apoe = [q for q in SUBQ.values() if q["pid"] == "G_rs429358" and q["target"] == "dementia" and q["fam"] == "G2D"]; assert len(apoe) == 4, len(apoe)
sets["cand_apoe"] = [item_sub(q) for q in sorted(apoe, key=lambda q: q["mod"])]
M40 = json.load(open(H + "out/motivation_examples.json")); d40 = M40["pools"]["target"]["ids"] + M40["pools"]["drug"]["ids"]; assert len(d40) == 19
sets["cand_d40"] = [item_suite(BYID[i]) for i in d40]
def swapped(msgs):
    u = msgs[1]["content"]; m = re.search(r"\nA\. (.*)\nB\. (.*)\nC\. ", u); assert m, u
    return [msgs[0], {"role": "user", "content": u[:m.start()] + f"\nA. {m.group(2)}\nB. {m.group(1)}\nC. " + u[m.end():]}]
CACHE = H + "out/frontier_calls.jsonl"; lock = threading.Lock(); done = {}
if os.path.exists(CACHE):
    for l in open(CACHE): r = json.loads(l); done[(r["model"], r["id"], r["order"])] = r
def call(model, it, order):
    k = (model, it["id"], order)
    if k in done: return done[k]
    msgs = it["messages"] if order == 0 else swapped(it["messages"])
    flags = ["--tools", "", "--system-prompt", msgs[0]["content"], "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands", "--output-format", "json"]
    FP.guard()   # 2026-12-12: strict reply parser and a cap on new calls (frontier_parse.py)
    for attempt in range(3):
        try:
            p = subprocess.run([QP.CLI, "-p", "--model", model] + flags + [msgs[1]["content"]], capture_output=True, text=True, timeout=300, env=QP.ENV, cwd=QP.CLEAN_CWD)
            d = json.loads(p.stdout); break
        except Exception as e: d = {"result": "", "error": repr(e)[:200]}
    res = d.get("result", "") or ""; mm = FP.parse(res, "ABC", cap=2000); u = d.get("usage", {}) or {}; web = u.get("server_tool_use") or {}
    r = dict(model=model, id=it["id"], order=order, letter=mm, cap=2000, reply=res[:2000], used=list((d.get("modelUsage") or {}).keys()),
             web=web.get("web_search_requests", 0) + web.get("web_fetch_requests", 0),
             intok=sum(int(u.get(k, 0) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")), error=d.get("error"))
    with lock:
        with open(CACHE, "a") as f: f.write(json.dumps(r) + "\n")
        os.chmod(CACHE, 0o600); done[k] = r
    return r
items = {it["id"]: it for s in sets.values() for it in s}
jobs = [(m, it, o) for m in MODELS for it in items.values() for o in (0, 1)]
print(f"{len(items)} questions, {len(jobs)} calls ({sum(1 for j in jobs if (j[0], j[1]['id'], j[2]) in done)} cached)", flush=True)
with ThreadPoolExecutor(a.workers) as ex: list(ex.map(lambda j: call(*j), jobs))
def answer(model, it):
    """option index chosen in the printed order for order 0; for order 1 mapped back; None if unparsable"""
    r0, r1 = done[(model, it["id"], 0)], done[(model, it["id"], 1)]
    i0 = "ABC".index(r0["letter"]) if r0["letter"] else None; i1 = "ABC".index(r1["letter"]) if r1["letter"] else None
    if i1 is not None and i1 < 2: i1 = 1 - i1
    return i0, i1
J = dict(rule=__doc__.split("Usage")[0], sets={k: [it["id"] for it in v] for k, v in sets.items()}, per={}, summary={})
for model in MODELS:
    for it in items.values():
        i0, i1 = answer(model, it); J["per"][f"{model}|{it['id']}"] = dict(asked=i0, swapped=i1, gold=it["gold"])
    for s, its in sets.items():
        both = [answer(model, it) for it in its]; g = [it["gold"] for it in its]
        acc0 = 100 * np.mean([b[0] == gg for b, gg in zip(both, g)]); accb = 100 * np.mean([b[0] == gg and b[1] == gg for b, gg in zip(both, g)])
        wrongdir = 100 * np.mean([b[0] is not None and b[0] < 2 and b[0] != gg for b, gg in zip(both, g)]); none = 100 * np.mean([b[0] == 2 for b in both])
        J["summary"][f"{model}|{s}"] = dict(n=len(its), acc_asked=round(acc0, 1), acc_both_orders=round(accb, 1), wrong_direction=round(wrongdir, 1), no_difference=round(none, 1))
QW = {}   # untrained open models: (asked, swapped) option index in the printed order
for sp in ("train", "val", "test"):
    o_ = json.load(open(D + f"out/subgroup/order_base__{sp}.json"))
    for q, a0, a1 in zip(o_["qids"], o_["pred_orig"], o_["pred_swap"]): QW[("Qwen2.5-7B", "sub|" + q)] = (int(a0), int(a1))
for r, nm in (("base", "Qwen2.5-7B"), ("base14", "Qwen2.5-14B"), ("base_q3", "Qwen3-14B")):
    o_ = json.load(open(H + f"out/{r}.json")); ix = {i: k for k, i in enumerate(o_["ids"])}
    for it in items.values():
        if it["id"] in ix:
            k = ix[it["id"]]; QW[(nm, it["id"])] = (int(o_["pred_orig"][k]), int(o_["pred"][k]))   # suite: answer as asked, position-free answer
J["qwen"] = {f"{m}|{i}": v for (m, i), v in QW.items() if i in items}
for nm in ("Qwen2.5-7B", "Qwen2.5-14B", "Qwen3-14B"):
    for s_, its in sets.items():
        v = [(QW[(nm, it["id"])], it["gold"]) for it in its if (nm, it["id"]) in QW]
        if len(v) == len(its): J["summary"][f"{nm}|{s_}"] = dict(n=len(v), acc_asked=round(100 * np.mean([a[0] == g for a, g in v]), 1), acc_both_orders=round(100 * np.mean([a[0] == g and a[1] == g for a, g in v]), 1),
                                                                 wrong_direction=round(100 * np.mean([a[0] < 2 and a[0] != g for a, g in v]), 1), no_difference=round(100 * np.mean([a[0] == 2 for a, g in v]), 1))
calls = list(done.values()); J["clean"] = dict(calls=len(calls), web=sum(r["web"] for r in calls), intok_max=max(r["intok"] for r in calls), unparsed=sum(r["letter"] is None for r in calls),
                                               models_used=sorted({u for r in calls for u in r["used"]}))
out = H + "out/frontier_examples.json"; json.dump(J, open(out, "w"), indent=1); os.chmod(out, 0o600)
print(json.dumps(J["clean"])); print(f"{'model|set':40s} {'n':>4s} {'asked':>6s} {'both':>6s} {'wrongdir':>8s} {'none':>6s}")
for k, v in J["summary"].items(): print(f"{k:40s} {v['n']:4d} {v['acc_asked']:6.1f} {v['acc_both_orders']:6.1f} {v['wrong_direction']:8.1f} {v['no_difference']:6.1f}")
