#!/usr/bin/env python3
"""Where in the network does the transferable change sit? Read-out of the LoRA mask evaluations (2026-12-03; d11_eval_lora_mask.py: the sft_s0 adapter with
lora_B zeroed outside the kept layers / modules; out/mask_<name>.json).
For every run, on the directional test questions of the four sets (UKB / MIMIC, one-entity / two-entity; unseen entities):
  forced     forced choice between the two named options, position-free margin (orig + swapped order)  - reference: none (chance 50, but bias inflates it)
  balanced   pair-balanced accuracy (d25; every entity-blind / target-blind strategy = 50)
  rank       within-group AUROC of the margin (d30; bias-free, blind = 50)
  3-opt      three-option accuracy on ALL test questions (gold 'no clear difference' included);  none = share answering 'no clear difference'
  recovered  (mask - untrained) / (full adapter - untrained) for balanced and rank
Untrained and full adapter are the position-free runs pf_base / pf_sft_s0 when present (else base / sft_s0, printed order only).
Usage: python d33_mask_report.py  ->  out/mask.txt / .json"""
import json, os, glob, numpy as np
import d25_within_pair as P
H = P.H; SETS = ["UKB one-entity", "UKB two-entity", "MIMIC one-entity", "MIMIC two-entity"]
B0 = "pf_base" if os.path.exists(H + "out/pf_base.json") else "base"; B1 = "pf_sft_s0" if os.path.exists(H + "out/pf_sft_s0.json") else "sft_s0"
MASKS = sorted(os.path.basename(f)[:-5] for f in glob.glob(H + "out/mask_*.json"))
RUNS = [B0] + MASKS + [B1]
def orient(x): m = x["meta"]; first = str(m["pid"]) if "pid_b" in m else str(m["a"]); return 1.0 if first == P.key(x)[1] else -1.0
def sides(co): Q = P.DATA[co]["Q"]; return [(a, b) if P.win(Q[a[0]]) == k[1] else (b, a) for k, (a, b) in P.DATA[co]["G"].items()]
_d = {}
def load(r):
    if r not in _d:
        d = json.load(open(H + f"out/{r}.json")); s1 = d.get("s1", {})
        _d[r] = ({i: (s[0] - s[1]) + ((s1[i][0] - s1[i][1]) if i in s1 else 0.0) for i, s in zip(d["ids"], d["s0"])}, dict(zip(d["ids"], d["pred"])), bool(s1))
    return _d[r]
def rank(m, co):
    num = den = 0.0
    for a, b in sides(co):
        ma, mb = m[a][:, None], m[b][None, :]; n = min(len(a), len(b)); num += n * ((ma > mb) + 0.5 * (ma == mb)).mean(); den += n
    return 100 * num / den
SET3 = {"UKB one-entity": "ukb_test_within", "UKB two-entity": "ukb_test_cross", "MIMIC one-entity": "mimic_test_within", "MIMIC two-entity": "mimic_test_cross"}
def score(r, co):
    m, p, pf = load(r); Q = P.DATA[co]["Q"]
    if not all(x["id"] in m for x in Q): return None
    mg = np.array([m[x["id"]] for x in Q]); v = np.array([float((0 if g > 0 else 1) == x["gold"]) for g, x in zip(mg, Q)])
    A = [x for x in P.S if x["set"] == SET3[co] and (x["core"] or co.startswith("MIMIC")) and x["id"] in p]
    return dict(forced=100 * v.mean(), balanced=P.bal(v, P.DATA[co]["G"]), rank=rank(mg * np.array([orient(x) for x in Q]), co),
                acc3=100 * np.mean([p[x["id"]] == x["gold"] for x in A]), none=100 * np.mean([p[x["id"]] == 2 for x in A]), position_free=pf)
J = {}; lines = []
def L(s=""): print(s, flush=True); lines.append(s)
L(f"untrained = {B0}, full adapter = {B1}")
for co in SETS:
    L(f"\n{co}"); L(f"  {'run':28s} {'forced':>7s} {'balanced':>9s} {'rank':>6s} {'3-opt':>6s} {'none':>6s}  recovered (balanced / rank)")
    S = {r: score(r, co) for r in RUNS if os.path.exists(H + f"out/{r}.json")}; S = {r: v for r, v in S.items() if v}
    for r, v in S.items():
        rec = ""
        if B0 in S and B1 in S and r not in (B0, B1):
            f = lambda k: (v[k] - S[B0][k]) / (S[B1][k] - S[B0][k]) if S[B1][k] != S[B0][k] else float("nan"); v["rec_bal"], v["rec_rank"] = f("balanced"), f("rank"); rec = f"{100 * v['rec_bal']:5.0f}% / {100 * v['rec_rank']:4.0f}%"
        J[f"{co}|{r}"] = v
        L(f"  {r:28s} {v['forced']:7.1f} {v['balanced']:9.1f} {v['rank']:6.1f} {v['acc3']:6.1f} {v['none']:6.1f}  {rec}")
json.dump(J, open(H + "out/mask.json", "w"), indent=1); open(H + "out/mask.txt", "w").write("\n".join(lines) + "\n")
