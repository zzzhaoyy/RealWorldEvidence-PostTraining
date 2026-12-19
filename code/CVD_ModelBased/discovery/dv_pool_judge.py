#!/usr/bin/env python3
"""Baselines, step 2 — the judge's verdict for EVERY randomly drawn claim (out/baseline/pool_s<seed>.json), so that any way of choosing among them can be scored afterwards.
Usage: python dv_pool_judge.py [seed=0] [workers=20]"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dv_env as E, dv_score as SC
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; W = int(sys.argv[2]) if len(sys.argv) > 2 else 20
P = json.load(open(E.OUT + f"baseline/pool_s{seed}.json")); cl = {c["family"]: c["claim"] for x in P for c in x["claims"]}
V = SC.judge(cl, f"pool_s{seed}", workers=W); print("claims", len(cl), {str(k): list(V.values()).count(k) for k in (0, 1, 2, "amb", "weak", "na")})
