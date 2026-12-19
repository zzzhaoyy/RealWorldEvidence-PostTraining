#!/usr/bin/env python3
"""A third example for the motivation figure (2026-12-10, request: APOE -> dementia, smokers or non-smokers - add this example to Figure 1).
Question (UK Biobank effect-modification family, subgroup/questions.json): G_rs429358|G2D|dementia|smoking - in which group of people is the per-allele odds
ratio of dementia for APOE rs429358 (the e4-defining SNP) stronger, current smokers or people who do not currently smoke? Chosen by hand, not drawn by a rule;
it is a training-split question of that family (no model of the motivation figure is trained, so the split does not matter there; the caption says so).
  build    per-group estimates in the held-out regions H1 and H2 (gated aggregates, as in d42_em_examples.py), the discovery region D, and a one-question suite
           in the format of suite.json for d10_eval.py (both orders of the two groups)  ->  out/em_apoe_suite.json
  collect  the untrained models' letters in both orders (d10_eval outputs em_apoe_<model>.json) and the frontier answers already collected by
           d41_frontier_examples.py  ->  out/em_apoe_example.json (mode 600)
Aggregates and question text only. Usage: python d49_em_apoe_smoking.py build|collect"""
import json, os, sys, hashlib
H = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"
sys.path.insert(0, D); sys.path.insert(0, D + "subgroup"); sys.path.insert(0, D + "kgx"); import dv_spec as S, subenv as SUB
QID = "G_rs429358|G2D|dementia|smoking"; HIGH = "current smokers"
Q = {q["qid"]: q for q in json.load(open(D + "out/subgroup/questions.json"))}; q = Q[QID]; G = json.load(open(D + "out/subgroup/grid.json"))
pid, fam, t, mod = QID.split("|"); c = next(c for c in G[pid] if c["fam"] == fam and c["target"] == t and c["mod"] == mod)
def held(fold, e):
    x = json.load(open(D + "out/judge/" + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"))["x"]; return tuple(x)
opts = q["options"]; gold = opts[q["gold"]]; lo = next(o for o in opts[:2] if o != HIGH)
MODELS = {"Qwen2.5-7B": "/path/to/scratch/models/Qwen2.5-7B-Instruct", "Qwen2.5-14B": "/path/to/scratch/models/Qwen2.5-14B-Instruct", "Qwen3-14B": "/path/to/scratch/models/Qwen3-14B"}
TAG = {"Qwen2.5-7B": "base7", "Qwen2.5-14B": "base14", "Qwen3-14B": "baseq3"}
if sys.argv[1] == "build":
    reg = {}
    for o, e in ((HIGH, c["claim"]["A"]), (lo, c["claim"]["B"])):
        h = {f: held(f, e) for f in ("H1", "H2")}; reg[o] = dict(H1=list(h["H1"]), H2=list(h["H2"]), pooled=list(S.ivw([h["H1"], h["H2"]])))
    other = HIGH if gold == lo else lo
    assert all(reg[gold][f][0] > reg[other][f][0] for f in ("H1", "H2")), reg            # the answer holds in both held-out regions
    dD = dict(zip((HIGH, lo), (e[0] for e in c["est"])))
    item = dict(id="sub|" + QID, set="em_apoe", messages=SUB.prompt(q), n_opt=3, gold=q["gold"], swap=True, core=True, meta=dict(family=fam, pid=pid, mod=mod))
    json.dump([item], open(H + "out/em_apoe_suite.json", "w")); json.dump(dict(id=QID, split=q["split"], question=q["question"], options=opts, gold=gold, regions=reg, regionD=dD), open(H + "out/em_apoe_build.json", "w"), indent=1)
    os.chmod(H + "out/em_apoe_build.json", 0o600); print("gold", gold, "| split", q["split"]); [print(" ", o, {f: round(v[0], 4) for f, v in r.items()}, "D", round(dD[o], 4)) for o, r in reg.items()]
else:
    B = json.load(open(H + "out/em_apoe_build.json")); out = dict(B, untrained={}, frontier={})
    for m, tg in TAG.items():
        d = json.load(open(H + f"out/em_apoe_{tg}.json")); i = d["ids"].index("sub|" + QID); s0 = d["s0"][i]; s1 = d["s1"]["sub|" + QID]
        a0, a1 = opts[max(range(3), key=lambda k: s0[k])], opts[max(range(3), key=lambda k: s1[k])]      # s1 is already mapped back to the printed positions
        out["untrained"][m] = dict(asked=a0, swapped=a1, position_free=opts[d["pred"][i]])
    FJ = json.load(open(H + "out/frontier_examples.json"))
    for m in ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"):
        r = FJ["per"].get(f"{m}|sub|{QID}")
        if r: out["frontier"][m] = dict(asked=opts[r["asked"]] if r["asked"] is not None else None, swapped=opts[r["swapped"]] if r["swapped"] is not None else None)
    json.dump(out, open(H + "out/em_apoe_example.json", "w"), indent=1); os.chmod(H + "out/em_apoe_example.json", 0o600); print(json.dumps({k: out[k] for k in ("gold", "untrained", "frontier")}, indent=1))
