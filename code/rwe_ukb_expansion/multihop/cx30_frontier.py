#!/usr/bin/env python3
"""Context questions: closed-book answers of Sonnet and Haiku (project rule 2026-12-04: frontier baselines are Sonnet and Haiku, no Opus).
Every lettered question of a context suite (cx10_build.py or cx11_profile_build.py) is asked once, with the system prompt and the question text the open
models get in drugbench/db_eval.py. UK Biobank question text only: it holds entity names and group definitions, no estimate and nothing about a person.
Clean CLI calls (recipe of downstream/x94_causal_frontier_refresh.py: no tools, no settings, no MCP, clean working directory). Strict parser
(downstream/frontier_parse.py); a reply without a readable letter counts as wrong (pred -1). New calls are capped by FRONTIER_MAX_NEW.
Cache: multihop/out/frontier_<prefix>_calls.jsonl (mode 600). Result in the format of db_eval.py: drugbench/out/<prefix>_<sonnet|haiku>.json, so that
cx20_score.py scores these runs beside the open models.
Usage: FRONTIER_MAX_NEW=<n> python cx30_frontier.py [--suite suite_cx.json --prefix cx] [--models sonnet,haiku] [--pairs N] [--threads 8] [--dry]
       --hint FILE puts one background paragraph in front of every question (control: does one sentence about groups do what training does)
       --pairs N keeps the first N pair-form pairs in a fixed hash order (both questions of a pair) plus nothing else; default is every lettered question."""
import argparse, collections, hashlib, json, os, re, subprocess, sys, threading
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__)) + "/"; B = os.path.dirname(H.rstrip("/")) + "/"
sys.path.insert(0, B + "downstream"); import frontier_parse as FP
sys.path.insert(0, "/path/to/cli_helpers/painpoint"); import q_prompts as QP
ap = argparse.ArgumentParser(); ap.add_argument("--suite", default=H + "suite_cx.json"); ap.add_argument("--prefix", default="cx"); ap.add_argument("--models", default="sonnet,haiku"); ap.add_argument("--pairs", type=int, default=0)
ap.add_argument("--hint", default="", help="file with a background paragraph put in front of every question; the prefix of cache and results gets the letter h")
ap.add_argument("--threads", type=int, default=8); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
# 2026-12-18 (request: more frontier models): sonnet46 and haiku45 are the earlier Sonnet and Haiku generation, still no Opus
MODEL = {"sonnet": "claude-sonnet-5-5", "haiku": "claude-haiku-5-5", "sonnet46": "claude-sonnet-4-6", "haiku45": "claude-haiku-4-5"}; SYS = "You are an expert in drug discovery, clinical pharmacology and clinical trials."   # SYS of drugbench/db_eval.py
S = [x for x in json.load(open(a.suite)) if x["mode"] == "letter"]; sha = hashlib.sha256(open(a.suite, "rb").read()).hexdigest()
if a.pairs:
    pf = sorted({x["meta"]["pair"] for x in S if "group" in x["meta"]}, key=lambda p: hashlib.blake2b(p.encode(), digest_size=6).hexdigest())[:a.pairs]; S = [x for x in S if x["meta"].get("pair") in set(pf) and "group" in x["meta"]]
HINT = open(a.hint).read().strip() + "\n\n" if a.hint else ""
if HINT: a.prefix += "h"
CACHE = H + f"out/frontier_{a.prefix}_calls.jsonl"; lock = threading.Lock(); done = {}; asked = collections.Counter()          # asked = calls that reached the model, per (model, question)
if os.path.exists(CACHE):
    for l in open(CACHE):
        r = json.loads(l); done[(r["model"], r["id"])] = r
        if not (bool(r.get("error")) or (not r.get("intok") and not r.get("used"))): asked[(r["model"], r["id"])] += 1
def norm(res):
    """2026-12-18: the earlier model generation leads its reply with a markdown heading ('# Answer: A', '# Answer: **A**', '# B'). The reply still LEADS with its
    answer, so the heading mark and bold marks around the letter are removed before the strict parser reads it. Nothing else is loosened."""
    r = re.sub(r"^#+\s*", "", (res or "").lstrip())
    return re.sub(r"^((?i:answer\s*(?:is)?\s*:?\s*))\*\*\s*", r"\1", r)
def failed(r):
    """a call that never reached the model (2026-12-18: the CLI returned its usage-limit notice as the result, with no input tokens and no model used)"""
    return bool(r.get("error")) or (not r.get("intok") and not r.get("used"))
STOP = threading.Event()
# 2026-12-18: FRONTIER_REASK_UNREADABLE=1 asks a question again (same prompt, at most REASK_MAX calls per question) when the stored reply has no readable letter.
# The choice depends on readability only, never on whether a reply was right. Every reply stays in the cache file. A reply that stays unreadable counts as wrong.
REASK = os.environ.get("FRONTIER_REASK_UNREADABLE") == "1"; REASK_MAX = 3
def unreadable(r, x): return not FP.parse(norm(r.get("reply") or ""), "".join(x["labels"]), cap=2000)
BY = {x["id"]: x for x in S}; todo = [(m, x["id"]) for m in a.models.split(",") for x in S if (MODEL[m], x["id"]) not in done or failed(done[(MODEL[m], x["id"])])
                                      or (REASK and unreadable(done[(MODEL[m], x["id"])], x) and asked[(MODEL[m], x["id"])] < REASK_MAX)]
print("suite", os.path.basename(a.suite), "| lettered questions", len(S), "| calls to make", len(todo), "| cached", len(done), flush=True)
def call(k):
    m, qid = k; x = BY[qid]; model = MODEL[m]; allowed = "".join(x["labels"])
    if STOP.is_set(): return None
    flags = ["--tools", "", "--system-prompt", SYS, "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands", "--output-format", "json"]
    d = {"result": "", "error": "no attempt"}; FP.guard()
    for attempt in range(3):
        try:
            p = subprocess.run([QP.CLI, "-p", "--model", model] + flags + [HINT + x["user"]], capture_output=True, text=True, timeout=300, env=QP.ENV, cwd=QP.CLEAN_CWD)
            d = json.loads(p.stdout); break
        except Exception as e: d = {"result": "", "error": repr(e)[:200]}
    res = d.get("result", "") or ""; u = d.get("usage", {}) or {}; web = u.get("server_tool_use") or {}
    r = dict(model=model, id=qid, letter=FP.parse(norm(res), allowed, cap=2000), status=FP.status(norm(res), allowed, cap=2000), reply=res[:2000], used=list((d.get("modelUsage") or {}).keys()),
             web=web.get("web_search_requests", 0) + web.get("web_fetch_requests", 0), intok=sum(int(u.get(z, 0) or 0) for z in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")), error=d.get("error") if not res else None)
    if failed(r):
        r["error"] = r["error"] or ("no model call: " + res[:120])
        if "limit" in res.lower(): STOP.set()          # usage limit reached: make no further calls in this run
    with lock:
        with open(CACHE, "a") as f: f.write(json.dumps(r) + "\n")
        os.chmod(CACHE, 0o600); done[(model, qid)] = r
        if not failed(r): asked[(model, qid)] += 1
    return r
if a.dry: raise SystemExit
if todo:
    with ThreadPoolExecutor(a.threads) as ex:
        for i, r in enumerate(ex.map(call, todo)):
            if (i + 1) % 200 == 0: print(f"   {i + 1}/{len(todo)}", flush=True)
    if STOP.is_set(): print("STOPPED: the CLI reported a usage limit; calls left unasked stay out of the result", flush=True)
for m in a.models.split(","):
    model = MODEL[m]; res = {}; chk = collections.Counter()
    for x in S:
        r = done.get((model, x["id"]))
        if r is None or failed(r): chk["not asked"] += 1; continue
        other = bool(r.get("used")) and any(model not in u for u in r["used"])
        if (r.get("reply") or "").lstrip().startswith("#"):          # stored before norm() existed: read the stored reply again
            al = "".join(x["labels"]); r = dict(r, letter=FP.parse(norm(r["reply"]), al, cap=2000), status=FP.status(norm(r["reply"]), al, cap=2000)); chk["heading mark removed"] += 1
        chk["other model" if other else "web" if r.get("web") else "no readable letter" if not r.get("letter") else "ok"] += 1
        if asked[(model, x["id"])] > 1: chk["asked more than once"] += 1
        res[x["id"]] = dict(pred=(x["labels"].index(r["letter"]) if r.get("letter") in x["labels"] and not other and not r.get("web") else -1), status=r.get("status"))
    out = B + f"drugbench/out/{a.prefix}_{m}.json"; json.dump(dict(name=f"{a.prefix}_{m}", model=model, adapter=None, suite=os.path.basename(a.suite), sha=sha, system=SYS, res=res, check=dict(chk)), open(out, "w"))
    n = len(res); acc = sum(res[x["id"]]["pred"] == x["gold"] for x in S if x["id"] in res) / max(1, n)
    print(m, "| answered", n, "of", len(S), "| call check", dict(chk), "| mean input tokens", round(sum(done[(model, i)]["intok"] for i in res) / max(1, n)), "| written", out, flush=True)
