#!/usr/bin/env python3
"""Is the knowledge already inside the untrained model? A ranking score that no answer bias can move (2026-12-03).

For every directional test question the model gives a margin m = score(option a) - score(option b) (position-free letter log-probabilities, out/<run>.json 's0').
Within one mixed group of d25_within_pair.py (one-entity form: same family and same two targets, entities differ; two-entity form: same family and same two
entities, targets differ) the 'rank score' is the probability that a question whose true winner is side a gets a larger margin than one whose true winner is side b
(ties count one half; Mann-Whitney AUROC x 100). Adding any constant to every margin of a group - a preference for one target, for the first option, for one entity -
leaves it unchanged; every entity-blind (one-entity form) or target-blind (two-entity form) strategy scores exactly 50. So:
  pair-balanced accuracy (d25)  = what the model ANSWERS, after its biases
  rank score (this script)       = what the model's margins ORDER correctly, before any threshold
If the untrained model already has a high rank score, training mainly moves the threshold (it reads out what the model ranks); if training raises the rank score,
the model orders entities better than before.
Groups weighted by the size of their smaller side, as in d25. Intervals: entity clusters resampled (d25 weights, 2,000 draws, seed 0).
Usage: python d30_latent.py   ->  out/latent.txt / out/latent.json"""
import json, sys, numpy as np
import d25_within_pair as P
H = P.H
SETS = ["UKB one-entity", "UKB two-entity", "MIMIC one-entity", "MIMIC two-entity"]
ARMS = [("base", "untrained 7B"), ("cpt2139", "CPT statements (2,139 steps)"), ("sft_s0", "SFT 9.6k seed 0"), ("sft_s1", "SFT 9.6k seed 1"), ("cpt_sft_s0", "CPT -> SFT"),
        ("ukb_only", "SFT UKB questions only"), ("mimic_only", "SFT MIMIC questions only"), ("sft_perm", "SFT, option order randomised"),
        ("div_K1_C2D", "UKB C2D only (1,800)"), ("div_K1_C2B", "UKB C2B only (1,800)"), ("div_K1_B2C", "UKB B2C only (1,800)"), ("div_K7_all", "UKB seven families (1,800)"),
        ("sft_INV", "SFT, every direction inverted"), ("F3_chat_all", "F3: chat template, all tokens"), ("inj_mixP", "QA + region-D profiles (mixed)"),
        ("inj_mixC", "QA + region-D comparisons (mixed)"), ("inj_seqP", "region-D profiles CPT -> SFT"), ("pf_base", "untrained, both orders"), ("pf_sft_s0", "SFT seed 0, both orders"),
        ("rl_v2", "SFT -> RL"), ("base14", "untrained 14B"), ("sft14", "SFT 14B"), ("base_q3", "untrained Qwen3-8B"), ("sft_q3", "SFT Qwen3-8B")]
_m = {}
def margin(a, co):
    if a not in _m:   # position-free margin (both option orders) when the run saved the swapped-order scores 's1' (d10_eval.py from 2026-12-03), else printed order only
        d = json.load(open(H + f"out/{a}.json")); s1 = d.get("s1", {}); _m[a] = {i: (s[0] - s[1]) + ((s1[i][0] - s1[i][1]) if i in s1 else 0.0) for i, s in zip(d["ids"], d["s0"])}
    s = _m[a]; return np.array([s.get(x["id"], np.nan) * orient(x) for x in P.DATA[co]["Q"]])
def orient(x):
    """+1 if option a of this question is the first name of its group key (sorted), else -1: margins of one group must point the same way"""
    m = x["meta"]; first = str(m["pid"]) if "pid_b" in m else str(m["a"]); k = P.key(x); assert first in k[1:], (k, first); return 1.0 if first == k[1] else -1.0
def sides(co):
    """each mixed group as (side whose winner is the first name of the key, the other side)"""
    Q = P.DATA[co]["Q"]; out = []
    for k, (a, b) in P.DATA[co]["G"].items():
        out.append((a, b) if P.win(Q[a[0]]) == k[1] else (b, a))
    return out
def has(a, co):
    try: return not np.isnan(margin(a, co)).any()
    except FileNotFoundError: return False
def rank(m, co, w=None):
    num = den = 0.0
    for a, b in sides(co):
        wa = np.ones(len(a)) if w is None else w[a]; wb = np.ones(len(b)) if w is None else w[b]
        if wa.sum() == 0 or wb.sum() == 0: continue
        ma, mb = m[a][:, None], m[b][None, :]; cmp = (ma > mb) + 0.5 * (ma == mb); auc = (wa[:, None] * wb[None, :] * cmp).sum() / (wa.sum() * wb.sum())
        n = min(wa.sum(), wb.sum()); num += n * auc; den += n
    return 100 * num / den if den else float("nan")
W = {co: list(P.weights(co)) for co in SETS}
def boot(co, f):
    G = P.DATA[co]["G"]; v = [f(G, w) for w in W[co]]; return float(f(G, None)), float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))
J = dict(rank={}, bal={}, diff={}, sets={co: dict(mixed_pairs=len(P.DATA[co]["G"]), questions=P.DATA[co]["nq"]) for co in SETS}); lines = []
def L(s=""): print(s, flush=True); lines.append(s)
L("Rank score (margins ordered correctly within mixed groups; any blind strategy = 50) and pair-balanced accuracy (forced choice answers), unseen entities.")
L(f"{'':34s} " + " | ".join(f"{co:>22s}" for co in SETS)); L(f"{'':34s} " + " | ".join(f"{'rank':>10s} {'answers':>11s}" for co in SETS))
for a, lab in ARMS:
    row = f"{lab:34s} "
    for co in SETS:
        if not has(a, co): row += f"{'-':>10s} {'-':>11s} | "; continue
        r = rank(margin(a, co), co); b = P.bal(P.one(a, co), P.DATA[co]["G"]); J["rank"][f"{co}|{a}"] = r; J["bal"][f"{co}|{a}"] = b; row += f"{r:10.1f} {b:11.1f} | "
    L(row)
L("\nDifferences with intervals (entity clusters resampled): rank score")
PAIRS = [("sft_INV", "base"), ("pf_sft_s0", "pf_base"), ("sft_s0", "base"), ("ukb_only", "base"), ("mimic_only", "base"), ("cpt2139", "base"), ("sft_perm", "base"), ("div_K1_C2B", "base"), ("sft14", "base14"), ("base14", "base")]
for a, b in PAIRS:
    out = []
    for co in SETS:
        if not (has(a, co) and has(b, co)): out.append(f"{co}: -"); continue
        ma, mb = margin(a, co), margin(b, co); d = boot(co, lambda G, w: rank(ma, co, w) - rank(mb, co, w)); J["diff"][f"rank|{co}|{a}-{b}"] = d; out.append(f"{d[0]:+5.1f} [{d[1]:+5.1f}, {d[2]:+5.1f}]")
    L(f"  {a:12s} - {b:8s}  " + "   ".join(out))
L("\nGap between what the untrained model ranks and what it answers (rank score minus pair-balanced accuracy), with intervals")
for a in ("base", "sft_s0"):
    out = []
    for co in SETS:
        ma = margin(a, co); va = P.one(a, co); d = boot(co, lambda G, w: rank(ma, co, w) - P.bal(va, G, w)); J["diff"][f"gap|{co}|{a}"] = d; out.append(f"{d[0]:+5.1f} [{d[1]:+5.1f}, {d[2]:+5.1f}]")
    L(f"  {a:12s} " + "   ".join(out))
L("\nShare of the SFT gain in answers that the untrained model's ranking already holds: (rank_base - 50) / (bal_sft - 50)")
for co in SETS:
    rb, bs, bb = J["rank"][f"{co}|base"], J["bal"][f"{co}|sft_s0"], J["bal"][f"{co}|base"]; J.setdefault("share", {})[co] = (rb - 50) / (bs - 50)
    L(f"  {co:18s} untrained answers {bb:5.1f}, untrained ranking {rb:5.1f}, SFT answers {bs:5.1f}, SFT ranking {J['rank'][co + '|sft_s0']:5.1f}  -> share {(rb - 50) / (bs - 50):.2f}")
open(H + "out/latent.txt", "w").write("\n".join(lines) + "\n"); json.dump(J, open(H + "out/latent.json", "w"), indent=1)
