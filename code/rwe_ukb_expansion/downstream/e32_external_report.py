#!/usr/bin/env python3
"""External cohort, step 3 (2026-12-03): do the answers carry over to FinnGen, a population none of the models saw? Reads out/fin_<run>.json (d10_eval.py on
suite_fin.json). Scores, all on questions with a clear true direction:
  forced choice   larger of the two named options (chance 50); reference: the entity-blind rule 'the option whose HR is usually further from 1' computed
                  leave-one-out from the OTHER questions' cells (outcome-level for one prior / two outcomes, prior-level for one outcome / two priors)
  pair-balanced   d25 (every blind strategy = 50)
  rank score      d30 (bias-free ordering of the margins inside mixed groups; blind = 50)
Differences to the untrained model: entity clusters resampled (2,000 draws, seed 0).
Usage: python e32_external_report.py [runs...]  ->  out/external_fin.txt / .json"""
import json, sys, os, math, collections, numpy as np
import d25_within_pair as P
H = P.H; FIN = json.load(open(H + "suite_fin.json")); P.S.extend(FIN)
P.DATA["FIN one prior"] = P.build("fin_within"); P.DATA["FIN one outcome"] = P.build("fin_cross")
SETS = ["FIN one prior", "FIN one outcome"]
REF = os.environ.get("E32_REF", "base")   # 2026-12-03: paired differences against this run (default: the untrained model); outputs keep their names only for the default
RUNS = sys.argv[1:] or ["base", "sft_s0", "sft_s1", "ukb_only", "mimic_only", "sft_INV", "F3_chat_all"]
def orient(x): m = x["meta"]; first = str(m["pid"]) if "pid_b" in m else str(m["a"]); return 1.0 if first == P.key(x)[1] else -1.0
def sides(co): Q = P.DATA[co]["Q"]; return [(a, b) if P.win(Q[a[0]]) == k[1] else (b, a) for k, (a, b) in P.DATA[co]["G"].items()]
_d = {}
def load(r):
    if r not in _d:
        d = json.load(open(H + f"out/fin_{r}.json")); s1 = d.get("s1", {})
        _d[r] = ({i: (s[0] - s[1]) + ((s1[i][0] - s1[i][1]) if i in s1 else 0.0) for i, s in zip(d["ids"], d["s0"])}, dict(zip(d["ids"], d["pred"])))
    return _d[r]
def fc(r, co): m, _ = load(r); return np.array([float((0 if m[x["id"]] > 0 else 1) == x["gold"]) for x in P.DATA[co]["Q"]])
def margin(r, co): m, _ = load(r); return np.array([m[x["id"]] * orient(x) for x in P.DATA[co]["Q"]])
def says_none(r, co): _, p = load(r); return 100 * np.mean([p[x["id"]] == 2 for x in P.DATA[co]["Q"]])
def rank(m, co, w=None):
    num = den = 0.0
    for a, b in sides(co):
        wa = np.ones(len(a)) if w is None else w[a]; wb = np.ones(len(b)) if w is None else w[b]
        if wa.sum() == 0 or wb.sum() == 0: continue
        ma, mb = m[a][:, None], m[b][None, :]; n = min(wa.sum(), wb.sum()); num += n * (wa[:, None] * wb[None, :] * ((ma > mb) + 0.5 * (ma == mb))).sum() / (wa.sum() * wb.sum()); den += n
    return 100 * num / den if den else float("nan")
def rule(co):
    """entity-blind reference: per option entity, median |log HR| over the OTHER questions in which it is an option (leave-this-question-out)"""
    Q = P.DATA[co]["Q"]; vals = collections.defaultdict(list)
    for i, x in enumerate(Q):
        for e, h in zip((x["meta"]["a"], x["meta"]["b"]), x["meta"]["hr"]): vals[e].append((i, abs(math.log(h))))
    out = []
    for i, x in enumerate(Q):
        ma = [v for j, v in vals[x["meta"]["a"]] if j != i]; mb = [v for j, v in vals[x["meta"]["b"]] if j != i]
        if not ma or not mb: out.append(0.5); continue
        a, b = np.median(ma), np.median(mb); out.append(0.5 if a == b else float((0 if a > b else 1) == x["gold"]))
    return np.array(out)
W = {co: list(P.weights(co)) for co in SETS}
def boot(co, f): v = [f(w) for w in W[co]]; return [float(f(None)), float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
J = dict(sets={co: dict(questions=len(P.DATA[co]["Q"]), mixed_groups=len(P.DATA[co]["G"]), clusters=P.DATA[co]["nc"]) for co in SETS}, runs={}, diff={}); lines = []
def L(s=""): print(s, flush=True); lines.append(s)
for co in SETS:
    G = P.DATA[co]["G"]; rr = rule(co); J["runs"][f"{co}|rule"] = dict(fc=100 * rr.mean())
    L(f"\n{co}: {len(P.DATA[co]['Q'])} directional questions, {len(G)} mixed groups, {P.DATA[co]['nc']} entity clusters")
    L(f"  {'entity-blind rule (leave-one-out)':36s} forced choice {100 * rr.mean():5.1f}   pair-balanced 50 / rank 50 by construction")
    for r in RUNS:
        if not os.path.exists(H + f"out/fin_{r}.json"): continue
        v = fc(r, co); m = margin(r, co); J["runs"][f"{co}|{r}"] = dict(fc=100 * v.mean(), bal=P.bal(v, G), rank=rank(m, co), says_none=says_none(r, co))
        L(f"  {r:36s} forced choice {100 * v.mean():5.1f}   pair-balanced {P.bal(v, G):5.1f}   rank {rank(m, co):5.1f}   says 'none' {says_none(r, co):4.1f}%")
    if os.path.exists(H + f"out/fin_{REF}.json"):
        vb, mb = fc(REF, co), margin(REF, co)
        for r in RUNS:
            if r == REF or not os.path.exists(H + f"out/fin_{r}.json"): continue
            v, m = fc(r, co), margin(r, co)
            d1 = boot(co, lambda w: (100 * (v * (1 if w is None else w)).sum() / (len(v) if w is None else w.sum())) - (100 * (vb * (1 if w is None else w)).sum() / (len(vb) if w is None else w.sum())))
            d2 = boot(co, lambda w: P.bal(v, G, w) - P.bal(vb, G, w)); d3 = boot(co, lambda w: rank(m, co, w) - rank(mb, co, w))
            J["diff"][f"{co}|{r}-{REF}"] = dict(fc=d1, bal=d2, rank=d3)
            L(f"    {r:16s} minus {'untrained' if REF == 'base' else REF}: forced choice {d1[0]:+5.1f} [{d1[1]:+.1f}, {d1[2]:+.1f}]  pair-balanced {d2[0]:+5.1f} [{d2[1]:+.1f}, {d2[2]:+.1f}]  rank {d3[0]:+5.1f} [{d3[1]:+.1f}, {d3[2]:+.1f}]")
sfx = "" if REF == "base" else f"_vs_{REF}"
json.dump(J, open(H + f"out/external_fin{sfx}.json", "w"), indent=1); open(H + f"out/external_fin{sfx}.txt", "w").write("\n".join(lines) + "\n")
