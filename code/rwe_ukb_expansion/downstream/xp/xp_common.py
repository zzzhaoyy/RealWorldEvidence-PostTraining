#!/usr/bin/env python3
"""Extrapolation-pattern exploration (2026-12-17): shared loaders. Exploratory, development analyses, aggregates only.
Held-out questions: suite_gconf.json (36 validation entities) and suite_gtest.json (39 test entities); training pool suite_gpool.json (93 entities).
Score = forced choice between the two directions on directional questions (gold != 2), both option orders added (as h12_scale_report.py)."""
import json, os, collections, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
def opts(x): L = x["messages"][1]["content"].split("\n\nOptions:\n", 1)[1].split("\n\n")[0].split("\n"); return [L[0][3:], L[1][3:]]
def ents(x): m = x["meta"]; return [m["pid"]] + ([m["pid_b"]] if "pid_b" in m else [])
def load_suite(f): return json.load(open(H + f))
def scores(name, S):
    """returns (choice among the two directions, three-option answer, margin A minus B) per question of S, NaN / -1 when the run lacks the question"""
    d = json.load(open(H + f"out/{name}.json")); s0 = dict(zip(d["ids"], d["s0"])); s1 = d.get("s1", {})
    ch = np.full(len(S), -1); th = np.full(len(S), -1); mg = np.full(len(S), np.nan)
    for i, x in enumerate(S):
        if x["id"] not in s0: continue
        v = np.array(s0[x["id"]][:3], float) + (np.array(s1[x["id"]][:3], float) if x["id"] in s1 else 0.0)
        ch[i] = int(v[:2].argmax()); th[i] = int(v.argmax()); mg[i] = v[0] - v[1]
    return ch, th, mg
POOL = None
def pool():
    global POOL
    if POOL is None: POOL = load_suite("suite_gpool.json")
    return POOL
def tkey(x):
    """template of a question = everything except the asked entity: type + the targets / modifier it names. Two-entity questions: type + the shared target."""
    m = x["meta"]; ty = m["type"]; op = ty.split("|")[0]; p = x["id"].split("|")
    if op == "row": return (ty, tuple(sorted(opts(x))))
    if op == "col": return (ty, p[5])                       # gc|col|str|X|FAM|target|e1|e2
    if op == "con": return (ty, p[-2], p[-1])               # ...|entity|FAM|target|modifier
    if op == "sgn": return (ty, p[-1])                      # ...|entity|FAM|target
    raise ValueError(ty)
