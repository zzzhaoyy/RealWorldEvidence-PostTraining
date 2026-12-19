#!/usr/bin/env python3
"""'Which is WEAKER?' versus 'which is STRONGER?' on the same test questions (2026-12-03; s10_build_weaker.py -> suite_weaker.json, out/weak_<run>.json).
Directional questions only, forced choice between the two named options, printed option order (as d25), chance 50.
  stronger   accuracy on the original question (out/<run>.json)
  weaker     accuracy on the reversed question (true answer = the other option)
  flips      share of questions on which the model picks a DIFFERENT option when the question is reversed (understanding: high; habit 'pick the
             strongly associated-looking option': low). If the model never flips, weaker = 100 - stronger.
  both       share right in both wordings (a model that ignores the wording cannot exceed min(stronger, 100 - stronger))
Usage: python s11_weaker_report.py [runs]  ->  out/weaker.txt / .json"""
import json, sys, os, numpy as np
import d25_within_pair as P
H = P.H; SETS = ["UKB one-entity", "UKB two-entity", "MIMIC one-entity", "MIMIC two-entity"]
RUNS = sys.argv[1:] or ["base", "sft_s0", "ukb_only", "mimic_only", "sft_INV"]
def pick(path):
    d = json.load(open(path)); return {i: int(np.argmax(s[:2])) for i, s in zip(d["ids"], d["s0"])}
J = {}; lines = []
def L(s=""): print(s, flush=True); lines.append(s)
L(f"{'run':12s} {'set':18s} {'n':>5s} {'stronger':>9s} {'weaker':>7s} {'flips':>6s} {'both':>6s}")
for r in RUNS:
    if not (os.path.exists(H + f"out/weak_{r}.json") and os.path.exists(H + f"out/{r}.json")): continue
    s, w = pick(H + f"out/{r}.json"), pick(H + f"out/weak_{r}.json")
    for co in SETS:
        Q = P.DATA[co]["Q"]; a = np.array([s[x["id"]] == x["gold"] for x in Q]); b = np.array([w[x["id"] + "|weak"] == 1 - x["gold"] for x in Q]); f = np.array([s[x["id"]] != w[x["id"] + "|weak"] for x in Q])
        J[f"{r}|{co}"] = dict(n=len(Q), stronger=100 * a.mean(), weaker=100 * b.mean(), flips=100 * f.mean(), both=100 * (a & b).mean())
        L(f"{r:12s} {co:18s} {len(Q):5d} {100 * a.mean():9.1f} {100 * b.mean():7.1f} {100 * f.mean():6.1f} {100 * (a & b).mean():6.1f}")
json.dump(J, open(H + "out/weaker.json", "w"), indent=1); open(H + "out/weaker.txt", "w").write("\n".join(lines) + "\n")
