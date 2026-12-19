#!/usr/bin/env python3
"""State of the training pool for a held-out one-entity question (copied unchanged from xp21_inherit_full.py): states(x) -> (direct, indirect, support minus contradict)."""
import sys, json, collections, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0]); import xp_common as X
P = X.pool()
def rowfact(x):
    op, pol, fam = x["meta"]["type"].split("|"); o = X.opts(x); k = (fam, tuple(sorted(o)))
    if x["gold"] == 2: return k, None
    w = o[x["gold"]]; return k, (w if pol == "str" else o[1 - x["gold"]])
def key(x):
    op = x["meta"]["type"].split("|")[0]; p = x["id"].split("|")
    if op == "row": return ("row",) + rowfact(x)[0], rowfact(x)[1]
    if op == "sgn": return ("sgn", x["meta"]["type"], p[-1]), (None if x["gold"] == 2 else x["gold"])
    if op == "con": return ("con", x["meta"]["type"], p[-2], p[-1]), (None if x["gold"] == 2 else X.opts(x)[x["gold"]])
    return None, None
# pool tallies: per template, the set of training entities behind each answer (an entity counts once per template)
DIR = collections.defaultdict(lambda: collections.defaultdict(set)); TG = collections.defaultdict(lambda: collections.Counter()); MOD = collections.defaultdict(lambda: collections.defaultdict(set))
for x in P:
    k, a = key(x)
    if k is None: continue
    DIR[k][a].add(x["meta"]["pid"])
    if k[0] == "con": MOD[(k[1], k[3])][(k[2], a)].add(x["meta"]["pid"])
for k, d in DIR.items():
    if k[0] != "row": continue
    fam, (a, b) = k[1], k[2]; na, nb, nn = len(d.get(a, ())), len(d.get(b, ())), len(d.get(None, ()))
    TG[(fam, a)].update(win=na, loss=nb, none=nn); TG[(fam, b)].update(win=nb, loss=na, none=nn)
def other(x, a):
    op = x["meta"]["type"].split("|")[0]
    if op == "sgn": return 1 - a
    o = X.opts(x); return o[1] if (a == o[0]) else o[0]
def states(x):
    k, a = key(x); d = DIR.get(k); op = k[0]
    if op == "row": oth = [t for t in k[2] if t != a][0]
    else: oth = other(x, a)
    if d:
        s, c = len(d.get(a, ())), len(d.get(oth, ())); st = "S" if s > c else "C" if c > s else "T" if s > 0 else "N"; return st, "-", s - c
    if op == "row":
        fam = k[1]; sc = {}
        for t in k[2]:
            c = TG.get((fam, t)); sc[t] = None if not c or sum(c.values()) == 0 else (c["win"] - c["loss"]) / sum(c.values())
        if sc[a] is None or sc[oth] is None or sc[a] == sc[oth]: return "A", "IA", 0
        return "A", ("IS" if sc[a] > sc[oth] else "IC"), 0
    if op == "con":
        m = MOD.get((k[1], k[3])); 
        if not m: return "A", "IA", 0
        s = sum(len(v) for (t, w), v in m.items() if w == a); c = sum(len(v) for (t, w), v in m.items() if w == oth); return "A", ("IS" if s > c else "IC" if c > s else "IA"), 0
    return "A", "IA", 0
