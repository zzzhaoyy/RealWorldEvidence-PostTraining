#!/usr/bin/env python3
"""Baselines, step 3 — the closed-book prior for every randomly drawn claim of the given splits (needed by the `eig` baseline, which picks claims by expected reward).
Usage: python dv_pool_prior.py [seed=0] [model=q27] [splits=test,val] [workers=6]"""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dv_env as E, dv_score as SC
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; model = sys.argv[2] if len(sys.argv) > 2 else "q27"; splits = (sys.argv[3] if len(sys.argv) > 3 else "test,val").split(","); W = int(sys.argv[4]) if len(sys.argv) > 4 else 6
keep = {p for s in splits for p in E.PIDS[s]}; P = json.load(open(E.OUT + f"baseline/pool_s{seed}.json")); cl = {c["family"]: c["claim"] for x in P if x["pid"] in keep for c in x["claims"]}
PI = SC.prior(cl, model, workers=W); print("claims", len(cl), "with a prior", len(PI))
