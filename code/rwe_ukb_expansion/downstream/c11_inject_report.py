#!/usr/bin/env python3
"""Did continued pre-training put NEW cohort knowledge into the model? Read-out of the CPT injection runs (2026-12-03; why_cpt/c10_build_inject.py).
The 26 clusters of UKB test entities were split at random into IN (their region-D effects were written into the training text) and OUT (never in any text).
Every run is compared on the SAME test questions, split by where their entities sit:
  one IN      one-entity questions about an IN entity          one OUT     one-entity questions about an OUT entity
  two IN      two-entity questions, both entities IN           two OUT     both entities OUT            (mixed IN/OUT pairs: reported, not used in the contrast)
Scores (all aggregates):
  3-opt      the model's three-option answer equals gold (gold from held-out regions H1+H2; 'no clear difference' gold included)
  forced     forced choice between the two named options on directional gold (position-free margin when both orders were scored)
  says none  share answering 'no clear difference'
  follows D  on the questions where the region-D verdict (the verdict written in the 'C' text: |z| of the difference of absolute effects >= 1.96) DIFFERS from
             gold, the share of answers equal to the region-D verdict. Region D is what the text contained, so following D where D and gold disagree is the
             trace of stored text, not of anything else the model could know.
Contrast that counts: (run minus reference) on IN minus (run minus reference) on OUT, reference = F3_chat_all (same QA rows, chat text, all tokens, no injected
text) and sft_s0. IN and OUT test clusters are resampled (2,000 draws, seed 0).
Usage: python c11_inject_report.py [runs]  ->  out/inject.txt / .json"""
import json, math, os, sys, collections, numpy as np
import d25_within_pair as P
H = P.H; W = H + "../cpt_focus_v1/why_cpt/"; SP = json.load(open(W + "data/inject_split.json")); IN, OUT = set(SP["in_entities"]), set(SP["out_entities"])
RUNS = sys.argv[1:] or ["base", "sft_s0", "F3_chat_all", "inj_mixP", "inj_mixC", "inj_seqP"]; REF = ["F3_chat_all", "sft_s0"]
G = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/grid.json")); CELL = {}
for p, cs in G.items():
    for c in cs:
        if c.get("d") is not None and c.get("se") and math.isfinite(c["d"]): CELL[(p, c["fam"], c["target"])] = c
def dverdict(x):
    m = x["meta"]; f = m["family"]
    cells = [(m["pid"], f, m["target"]), (m["pid_b"], f, m["target"])] if "pid_b" in m else [(m["pid"], f, m["a"]), (m["pid"], f, m["b"])]
    a, b = CELL[cells[0]], CELL[cells[1]]; z = (abs(a["d"]) - abs(b["d"])) / math.hypot(a["se"], b["se"]); return 0 if z >= 1.96 else 1 if z <= -1.96 else 2
def where(x):
    m = x["meta"]; e = {str(m["pid"])} | ({str(m["pid_b"])} if "pid_b" in m else set()); one = "pid_b" not in m
    if e <= IN: return ("one IN" if one else "two IN")
    if e <= OUT: return ("one OUT" if one else "two OUT")
    return "two mixed"
SUB = ["one IN", "one OUT", "two IN", "two OUT", "two mixed"]
Q = [x for x in P.S if x["set"] in ("ukb_test_within", "ukb_test_cross") and x["core"]]
BY = {s: [x for x in Q if where(x) == s] for s in SUB}
DV = {x["id"]: dverdict(x) for x in Q}
def clw(qs):
    C = [P.cl(x) for x in qs]; names = sorted({c for cs in C for c in cs}); ix = {c: i for i, c in enumerate(names)}; K = max(len(c) for c in C); M = np.full((len(qs), K), len(names))
    for r, cs in enumerate(C): M[r, :len(cs)] = [ix[c] for c in cs]
    rng = np.random.default_rng(0); out = []
    for _ in range(2000): m = np.append(np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)), 1).astype(float); out.append(m[M].prod(1))
    return out, len(names)
WB = {s: clw(BY[s]) for s in SUB}
_d = {}
def load(r):
    if r not in _d:
        d = json.load(open(H + f"out/{r}.json")); s1 = d.get("s1", {})
        _d[r] = (dict(zip(d["ids"], d["pred"])), {i: (s[0] - s[1]) + ((s1[i][0] - s1[i][1]) if i in s1 else 0.0) for i, s in zip(d["ids"], d["s0"])})
    return _d[r]
def vec(r, s):
    p, m = load(r); qs = BY[s]
    g = np.array([x["gold"] for x in qs]); pr = np.array([p[x["id"]] for x in qs]); fc = np.array([0 if m[x["id"]] > 0 else 1 for x in qs]); dv = np.array([DV[x["id"]] for x in qs])
    return dict(acc3=(pr == g).astype(float), forced=np.where(g != 2, (fc == g).astype(float), np.nan), none=(pr == 2).astype(float), followD=np.where(dv != g, (pr == dv).astype(float), np.nan))
def mean(v, w=None):
    ok = ~np.isnan(v); w = np.ones(len(v)) if w is None else w
    return 100 * (v[ok] * w[ok]).sum() / w[ok].sum() if w[ok].sum() else float("nan")
J = dict(split={s: dict(questions=len(BY[s]), clusters=WB[s][1], directional=int(sum(x["gold"] != 2 for x in BY[s])), d_differs=int(sum(DV[x["id"]] != x["gold"] for x in BY[s]))) for s in SUB}, runs={}, did={})
lines = []
def L(s=""): print(s, flush=True); lines.append(s)
L("questions per subset: " + ", ".join(f"{s} {J['split'][s]['questions']} ({J['split'][s]['clusters']} clusters, region D differs from gold on {J['split'][s]['d_differs']})" for s in SUB))
have = [r for r in RUNS if os.path.exists(H + f"out/{r}.json")]
for met, lab in [("acc3", "three-option accuracy"), ("forced", "forced choice, directional gold"), ("none", "says 'no clear difference' (%)"), ("followD", "follows region D where D differs from gold (%)")]:
    L(f"\n{lab}"); L(f"  {'run':14s} " + " ".join(f"{s:>10s}" for s in SUB))
    for r in have:
        v = [mean(vec(r, s)[met]) for s in SUB]; J["runs"].setdefault(r, {})[met] = dict(zip(SUB, v))
        L(f"  {r:14s} " + " ".join(f"{x:10.1f}" for x in v))
L("\nIN-minus-OUT contrast of the gain over a reference (only text about IN entities was injected; > 0 = the injected text helped where it applies)")
for r in have:
    for ref in REF:
        if r == ref or ref not in have or r in REF: continue
        for met in ("acc3", "forced", "followD"):
            for form in ("one", "two"):
                a, b = f"{form} IN", f"{form} OUT"; vi, vo, ri, ro = vec(r, a)[met], vec(r, b)[met], vec(ref, a)[met], vec(ref, b)[met]
                gi = mean(vi) - mean(ri); go = mean(vo) - mean(ro)
                bs = [(mean(vi, wi) - mean(ri, wi)) - (mean(vo, wo) - mean(ro, wo)) for wi, wo in zip(WB[a][0], WB[b][0])]
                lo, hi = np.nanpercentile(bs, [2.5, 97.5]); J["did"][f"{r}-{ref}|{met}|{form}"] = dict(gain_in=gi, gain_out=go, did=gi - go, lo=float(lo), hi=float(hi))
                L(f"  {r:10s} - {ref:12s} {met:8s} {form}-entity: gain IN {gi:+5.1f}  gain OUT {go:+5.1f}  IN minus OUT {gi - go:+5.1f} [{lo:+.1f}, {hi:+.1f}]")
json.dump(J, open(H + "out/inject.json", "w"), indent=1); open(H + "out/inject.txt", "w").write("\n".join(lines) + "\n")
