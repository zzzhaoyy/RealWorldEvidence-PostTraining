#!/usr/bin/env python3
"""Is there anything for a 'what to look up' policy to learn? CPU only, from stored model replies.
Setting (unseen entities): a three-of-ten list question; the agent may look up the DISCOVERY-region estimate (region D of the effect grid) of k of the ten candidates before
answering; the answer is scored against the held-out regions (never against D). Belief about a candidate = the D estimate if it was looked up, otherwise the number the model
itself gives closed-book (stored replies of g40_eval.py). The agent then names the three largest beliefs.
Policies for choosing the k look-ups: none | random | the model's own top-k | the k candidates closest to the cut between its 3rd and 4th | oracle (the best k-subset in hindsight, k <= 3).
If 'closest to the cut' is not clearly above 'random', and the oracle is not clearly above the best rule, a learned look-up policy (RL) has no room.
Usage: python x60_lookup_headroom.py [model name = sft_all2]"""
import json, os, sys, re, itertools, random
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gcommon as C
ROOT = "/path/to/workspace/CVD_ModelBased/discovery/"; A = sys.argv[1] if len(sys.argv) > 1 else "sft_all2"
G = json.load(open(ROOT + "out/rl/grid.json")); DREG = {f"{pid}|{c['fam']}|{c['target']}": abs(c["d"]) for pid, cs in G.items() for c in cs if c.get("d") is not None}
SCALE = {"C2D": "ratio", "C2B": "sd"}; REP = json.load(open(C.HERE + f"out/{A}.json"))["replies"]; lst = json.load(open(C.HERE + "list_test.json")); rng = random.Random(0)
def cands(q): return [f"{q['pid']}|{q['fam']}|{t}" for t in re.findall(r"^[A-J]\. (.+)$", q["messages"][1]["content"], flags=re.M)]
def score(q, belief): pick = sorted(range(10), key=lambda i: -belief[i])[:3]; return sum(q["gains"][i] for i in pick) / sum(q["gains"][i] for i in q["best"])
rows = []; miss = 0
for q in lst:
    cs = cands(q); assert len(cs) == 10
    m = [C.parse_num(REP.get("num|" + c, ""), SCALE[q["fam"]]) for c in cs]; d = [DREG.get(c) for c in cs]
    if any(x is None for x in m) or any(x is None for x in d): miss += 1; continue
    rows.append((q, [abs(x) for x in m], d))
print(f"model {A}: {len(rows)} list questions on unseen entities ({miss} skipped: a number or a D estimate missing)")
def run(k, how):
    out = []
    for q, m, d in rows:
        order = sorted(range(10), key=lambda i: -m[i])
        if how == "none": S = []
        elif how == "random": S = None
        elif how == "top": S = order[:k]
        elif how == "cut":                                   # candidates whose model value is closest to the midpoint between the 3rd and the 4th
            mid = (m[order[2]] + m[order[3]]) / 2; S = sorted(range(10), key=lambda i: abs(m[i] - mid))[:k]
        elif how == "oracle": S = "oracle"
        def bel(S): return [d[i] if i in S else m[i] for i in range(10)]
        if S is None: out.append(np.mean([score(q, bel(rng.sample(range(10), k))) for _ in range(30)]))
        elif S == "oracle": out.append(max(score(q, bel(s)) for s in itertools.combinations(range(10), k)))
        else: out.append(score(q, bel(S)))
    return 100 * float(np.mean(out))
print(f"  no look-up (the model's own numbers)        {run(0, 'none'):5.1f}     [direct list answer of the same model: {100 * np.mean([C.score_list(REP[q['id']], q['gains'], q['best']) or 0 for q, _, _ in rows]):.1f}]")
print(f"  all ten looked up (region D alone)          {run(10, 'top'):5.1f}")
print(f"  {'look-ups':>10s}{'random':>9s}{'own top-k':>11s}{'near the cut':>14s}{'oracle subset':>15s}")
for k in (1, 2, 3, 5):
    print(f"  {k:10d}{run(k, 'random'):9.1f}{run(k, 'top'):11.1f}{run(k, 'cut'):14.1f}" + (f"{run(k, 'oracle'):15.1f}" if k <= 3 else f"{'-':>15s}"))
