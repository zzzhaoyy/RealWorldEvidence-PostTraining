#!/usr/bin/env python3
"""MIMIC-IV, step 10 — a frontier model, untrained and closed-book, on a random sample of the MIMIC test questions (how much of this evidence does a strong model already know?).
The prompts contain the question text only (condition names and the description of the comparison): no data, no answers. Calls go through the clean CLI recipe (no tools, no memory, neutral system prompt).
Each question is asked once, with the options in a random but fixed order. Usage: python mimic/m50_frontier.py [model=opus] [n_per_form=250] [rev_groups=80] [workers=5]  ->  out/mimic/frontier_<model>.json (resumable)"""
import sys, os, json, time, random, re, collections, threading
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, "/path/to/cli_helpers")
import menv as E, claude_clean as cc
model = sys.argv[1] if len(sys.argv) > 1 else "opus"; NF = int(sys.argv[2]) if len(sys.argv) > 2 else 250; NG = int(sys.argv[3]) if len(sys.argv) > 3 else 80; W = int(sys.argv[4]) if len(sys.argv) > 4 else 5
T = E.questions("test"); rnd = random.Random(0); qs = []
for form in ("within", "cross"): x = [q for q in T if q["form"] == form]; rnd.shuffle(x); qs += x[:NF]
RV = E.questions("rev_test"); gs = sorted({q["group"] for q in RV}); rnd.shuffle(gs); keep = set(gs[:NG]); qs += [q for q in RV if q["group"] in keep]
cache = E.OUT + f"frontier_{model}.jsonl"; done = {}; lock = threading.Lock()
if os.path.exists(cache):
    for l in open(cache):
        try: x = json.loads(l); done[x["qid"]] = x
        except Exception: pass
def one(q):
    key = q["qid"] + "|" + q["form"]
    if key in done: return
    sw = random.Random(key).random() < 0.5; qq = dict(q, options=[q["options"][1], q["options"][0], q["options"][2]]) if sw else q; m = E.prompt(qq); p = m[0]["content"] + "\n\n" + m[1]["content"]
    for k in range(4):
        try: o = cc.call(p, model, timeout=300)
        except Exception: o = {"text": ""}
        g = re.search(r"\b([ABC])\b", (o.get("text") or "").upper())
        if g:
            a = "ABC".index(g.group(1)); a = {0: 1, 1: 0, 2: 2}[a] if sw else a
            with lock:
                done[key] = dict(qid=key, pred=a, swapped=sw, models=o.get("models"))
                with open(cache, "a") as f: f.write(json.dumps(done[key]) + "\n")
            return
        time.sleep(15 * (k + 1))
with ThreadPoolExecutor(W) as ex: list(ex.map(one, qs))
got = [q for q in qs if q["qid"] + "|" + q["form"] in done]; json.dump(dict(name=model, keys=[q["qid"] + "|" + q["form"] for q in got], pred=[done[q["qid"] + "|" + q["form"]]["pred"] for q in got]), open(E.OUT + f"frontier_{model}.json", "w"))
for form in ("within", "cross", "rev"):
    x = [q for q in got if q["form"] == form]; p = [done[q["qid"] + "|" + q["form"]]["pred"] for q in x]; print(f"{model} {form}: {len(x)} answered | accuracy {100 * sum(a == q['gold'] for a, q in zip(p, x)) / max(len(x), 1):.1f} | answers {dict(collections.Counter(p))}", flush=True)
