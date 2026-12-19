#!/usr/bin/env python3
"""RL set, version 2: numbers only, and INCLUDING the imprecise cells that the supervised forms throw away.
Why: in the first RL set the list half had nothing left to learn (sampled score 0.97, the same entity's cells had been seen in SFT), and a graded reward is the natural way to use
evidence whose value is only known up to its standard error: the reward forgives an error up to one standard error (effective error = max(0, |answer - estimate| - se)),
whereas a supervised target must commit to the noisy point estimate.
  num_rl2.json = the RL half of the precise cells (num_rl.json) + every imprecise cell of the training entities (standard error above the precise-cell limit, but finite and
                 below 0.5 on the log scale / 0.15 SD), each with its standard error. Same entity rules as g10_build.py. No patient data.
Usage: python g11_build_noisy.py"""
import sys, os, json, hashlib, collections, math, random
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; ROOT = "/path/to/workspace/CVD_ModelBased/discovery/"; sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "kgx"); sys.path.insert(0, HERE)
import dv_spec as S, kgenv as K, gcommon as C
G = json.load(open(ROOT + "out/rl/grid.json")); T2 = K.T2
def held(fold, e):
    f = ROOT + "out/judge/" + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
    if not os.path.exists(f): return None
    x = json.load(open(f))["x"]; return tuple(x) if x else None
def is_eval_entity(t): return any((p + t) in T2 and T2[p + t]["split"] != "train" for p in ("C_", "G_", "R_"))
SCALE = {"C2D": "ratio", "B2C": "ratio", "C2B": "sd", "R2B": "sd"}; SEMAX = {"ratio": 0.10, "sd": 0.03}; SECAP = {"ratio": 0.5, "sd": 0.15}; TYP = json.load(open(HERE + "typical.json"))
def fmt_gold(fam, d): return f"{math.exp(d):.2f}" if SCALE[fam] == "ratio" else f"{d:+.2f}"
se_of = {c["cid"]: c["se"] for c in json.load(open(HERE + "cells.json"))}; rows = json.load(open(HERE + "num_rl.json"))
for r in rows: r["se"] = se_of[r["id"][4:]]; r["precise"] = True
have = {c for c in se_of}; noisy = []
for pid in sorted(G):
    x = T2[pid]
    if x["split"] != "train": continue
    for c in G[pid]:
        fam = c["fam"]; cid = f"{pid}|{fam}|{c['target']}"
        if fam not in SCALE or cid in have or is_eval_entity(c["target"]): continue
        h1, h2 = held("H1", c["claim"]["E"]), held("H2", c["claim"]["E"])
        if not (h1 and h2): continue
        d, s = S.ivw([h1, h2])
        if not (math.isfinite(d) and SEMAX[SCALE[fam]] < s <= SECAP[SCALE[fam]]): continue
        noisy.append(dict(id="num|" + cid, form="num", fam=fam, pid=pid, cluster=x["cluster"], target=c["target"], split="train", scale=SCALE[fam], gold=round(d, 4), se=round(s, 4), precise=False, typical=TYP["target"].get(f"{fam}|{c['target']}", TYP["family"][fam]), source_split="train",
                          messages=[{"role": "system", "content": C.SYS}, {"role": "user", "content": C.NUMQ[fam](x["entity"], c["target"])}, {"role": "assistant", "content": fmt_gold(fam, d)}]))
allr = rows + noisy; assert len({r["id"] for r in allr}) == len(allr); random.Random(2).shuffle(allr); json.dump(allr, open(HERE + "num_rl2.json", "w"))
print("RL set v2:", len(allr), "numeric questions | precise (RL half)", len(rows), "| imprecise", len(noisy), "| by family", dict(collections.Counter((r["fam"], r["precise"]) for r in allr)))
for f in SCALE:
    q = [r for r in noisy if r["fam"] == f]
    if q: print(f"   imprecise {f}: n {len(q)} | median standard error {np.median([r['se'] for r in q]):.3f} | tolerance of the reward {C.TOL[f]:.3f}")
