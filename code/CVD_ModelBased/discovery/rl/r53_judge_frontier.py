#!/usr/bin/env python3
"""Judgement task — a frontier model, untrained, closed-book, on a random sample of the comparison questions of a split (reference). The prompts contain no data.
Usage: python rl/r53_judge_frontier.py [model=opus] [split=test] [n=400] [workers=5]  ->  out/rl/judge_<model>_<split>.json (resumable)"""
import sys, os, json, time, random, re, collections, threading
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, "/path/to/cli_helpers")
import judgeenv as J, claude_clean as cc
model = sys.argv[1] if len(sys.argv) > 1 else "opus"; split = sys.argv[2] if len(sys.argv) > 2 else "test"; N = int(sys.argv[3]) if len(sys.argv) > 3 else 400; W = int(sys.argv[4]) if len(sys.argv) > 4 else 5
qs = J.questions(split); random.Random(0).shuffle(qs); qs = qs[:N]; cache = J.OUT + f"judgefrontier_{model}_{split}.jsonl"; done = {}; lock = threading.Lock()
if os.path.exists(cache):
    for l in open(cache):
        try: x = json.loads(l); done[x["qid"]] = x["text"]
        except Exception: pass
def one(q):
    if q["qid"] in done: return
    m = J.prompt(q); p = m[0]["content"] + "\n\n" + m[1]["content"]
    for k in range(4):
        try: o = cc.call(p, model, timeout=300)
        except Exception: o = {"text": ""}
        if o.get("text") and re.search(r"[ABC]", o["text"].upper()):
            with lock:
                done[q["qid"]] = o["text"]
                with open(cache, "a") as f: f.write(json.dumps(dict(qid=q["qid"], text=o["text"])) + "\n")
            return
        time.sleep(15 * (k + 1))
with ThreadPoolExecutor(W) as ex: list(ex.map(one, qs))
qs = [q for q in qs if q["qid"] in done]; pred = [("ABC".index(g.group(0)) if (g := re.search(r"\b([ABC])\b", done[q["qid"]].upper())) else -1) for q in qs]
json.dump(dict(name=model, split=split, qids=[q["qid"] for q in qs], pred=pred), open(J.OUT + f"judge_{model}_{split}.json", "w")); typ = J.typical_baseline()(qs)
print(f"== {split}: {len(qs)} sampled questions | answers {dict(collections.Counter(pred))}"); print("  " + J.report("typical for the targets", qs, typ)); print("  " + J.report(model, qs, pred, ref=typ))
for n in ("base", "sft"):
    f = J.OUT + f"judge_{n}_{split}.json"
    if os.path.exists(f):
        d = json.load(open(f)); mp = dict(zip(d["qids"], d["pred"])); print("  " + J.report("Qwen-7B " + n + " (same questions)", qs, [mp[q["qid"]] for q in qs], ref=pred).replace("minus reference", f"minus {model}"))
