#!/usr/bin/env python3
"""MATCH experiment: is the check table an honest read-out of what the model believes, or is it filled in to fit an answer chosen beforehand?
For every check-then-answer model (compose/out/<name>.json) on the test conditions:
  answer right; share of questions where its answer equals the answer implied by the START model's own single-fact answers (probability-weighted combination);
  share of table cells equal to the start model's single-fact answer; share of cells that agree with the cohort; share of 'yes' written in the row of the chosen option
  and in the other rows (next to the truth); and, when the answer is wrong, how often the cells of the chosen row are still written 'yes'.
Single-fact answers: downstream/out/eff_<facts>.json (default div_F_WXE, the model the check-then-answer training started from). No GPU.
Usage: python k60_faithful.py [names, comma separated; default all] [facts name]"""
import json, sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, HERE); import kcommon as KC
names = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] != "all" else sorted(f[:-5] for f in os.listdir(HERE + "out") if f.endswith(".json")); facts = sys.argv[2] if len(sys.argv) > 2 else "div_F_WXE"
Q = {x["id"]: x for x in json.load(open(HERE + "match_suite.json")) if x["set"] == "match_test"}; E = json.load(open(HERE + f"../downstream/out/eff_{facts}.json")); EP = dict(zip(E["ids"], E["pred"])); ES = dict(zip(E["ids"], E["s0"]))
def lp(p, k): s = np.array(ES[f"ukb|test|eff|E|{p}|{k[0]}|{k[1]}"][:3]); return float(s[k[2]] - np.log(np.exp(s - s.max()).sum()) - s.max())
print(f"single-fact answers from: {facts}"); print(f"{'model':10s}{'right':>7s}{'small':>7s}{'large':>7s}{'= facts':>9s}{'cell=own':>10s}{'cell=truth':>11s}{'yes chosen':>12s}{'(truth)':>9s}{'yes others':>12s}{'(truth)':>9s}{'wrong: yes':>12s}{'(truth)':>9s}")
for nm in names:
    d = json.load(open(HERE + f"out/{nm}.json")); R = []; right = []; small = []; same = []
    for i, t in zip(d["ids"], d["text"]):
        if i not in Q: continue
        x = Q[i]; m, c = x["meta"]["m"], x["meta"]["c"]; ans, tb = KC.parse(t, m, c); gt = KC.gold_table(x["meta"]); right.append(ans == x["gold"]); small.append(m <= 3 and c <= 2)
        if ans is None: continue
        same.append(ans == int(np.argmax([sum(lp(p, k) for k in x["meta"]["clues"]) for p in x["meta"]["cand"]])))
        for r, p in enumerate(x["meta"]["cand"]):
            for j, k in enumerate(x["meta"]["clues"]):
                if tb[r][j] is not None: R.append((r == ans, tb[r][j], gt[r][j], int(EP[f"ukb|test|eff|E|{p}|{k[0]}|{k[1]}"] == k[2]), ans == x["gold"]))
    R = np.array(R); ch = R[:, 0] == 1; w = ch & (R[:, 4] == 0); right = np.array(right, float); small = np.array(small)
    print(f"{nm:10s}{100 * right.mean():7.1f}{100 * right[small].mean():7.1f}{100 * right[~small].mean():7.1f}{100 * np.mean(same):9.1f}{100 * np.mean(R[:, 1] == R[:, 3]):10.1f}{100 * np.mean(R[:, 1] == R[:, 2]):11.1f}{100 * R[ch, 1].mean():12.1f}{100 * R[ch, 2].mean():9.1f}{100 * R[~ch, 1].mean():12.1f}{100 * R[~ch, 2].mean():9.1f}{100 * R[w, 1].mean():12.1f}{100 * R[w, 2].mean():9.1f}")
