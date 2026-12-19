#!/usr/bin/env python3
"""xp21 (exploratory, 2026-12-17): under the FULL pool training (gv_V14439, five seeds), where do one-entity questions about unseen entities gain?
For every held-out one-entity question the state of the training pool is read at three depths:
  direct     the same template in the pool (row: family + target pair, both polarities; sgn: type + target; con: type + target + modifier):
             S most training entities have the same answer, C most have the other answer, T tie, N only 'no clear difference', A template absent
  indirect   (row, template absent) each target's record against OTHER targets in the pool (wins minus losses over all its pairs of the family): IS / IC / IA
             (con, template absent) the same modifier with other targets of the type: IS / IC / IA
Reported: accuracy of the untrained model, the trained model, the permuted control by state; per entity, the share of its questions in each state against its gain.
Aggregates only. Usage: python xp/xp21_inherit_full.py -> out/xp_inherit_full.json"""
import sys, json, collections, numpy as np
from scipy.stats import spearmanr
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
OUT = {}
for u, sf, base, suf in (("val", "suite_gconf.json", "gr_BASE_test", "conf"), ("test", "suite_gtest.json", "g_test_base", "dev")):
    S = X.load_suite(sf); I = [i for i, x in enumerate(S) if x["meta"]["type"].split("|")[0] in ("row", "sgn", "con") and x["gold"] != 2]; gold = np.array([S[i]["gold"] for i in I]); op = np.array([S[i]["meta"]["type"].split("|")[0] for i in I])
    acc = {"untrained": (X.scores(base, S)[0][I] == gold).astype(float), "trained": np.mean([(X.scores(f"gv_V14439_s{s}_{suf}", S)[0][I] == gold) for s in (20, 21, 22, 23, 24)], 0), "permuted": np.mean([(X.scores(f"gv_P14439_s{s}_{suf}", S)[0][I] == gold) for s in (20, 21, 22)], 0)}
    ST = [states(S[i]) for i in I]; d = np.array([s[0] for s in ST]); ind = np.array([s[1] for s in ST]); res = {}
    print(f"\n== {u} entities")
    for o in ("row", "con", "sgn"):
        m = op == o; tab = []
        for lab, sel in [("same answer as most training entities (S)", m & (d == "S")), ("other answer than most training entities (C)", m & (d == "C")), ("training entities split evenly (T)", m & (d == "T")), ("training entities all say 'no clear difference' (N)", m & (d == "N")),
                         ("template absent, target records point to the answer (IS)", m & (d == "A") & (ind == "IS")), ("template absent, target records point the other way (IC)", m & (d == "A") & (ind == "IC")), ("template absent, no record (IA)", m & (d == "A") & (ind == "IA"))]:
            if sel.sum() == 0: continue
            tab.append(dict(state=lab, n=int(sel.sum()), share=round(100 * sel.sum() / m.sum(), 1), **{k: round(100 * float(v[sel].mean()), 1) for k, v in acc.items()}))
        res[o] = tab; print(f" {o}: {int(m.sum())} directional questions | all: " + " ".join(f"{k} {100*v[m].mean():.1f}" for k, v in acc.items()))
        for t in tab: print(f"    {t['state']:62s} n {t['n']:5d} ({t['share']:4.1f}%)  untrained {t['untrained']:5.1f}  trained {t['trained']:5.1f}  permuted {t['permuted']:5.1f}")
    # per entity (one-entity questions): conformity = share S+IS minus share C+IC
    ent = np.array([S[i]["meta"]["pid"] for i in I]); rows = []
    for e in sorted(set(ent)):
        m = ent == e
        if m.sum() < 20: continue
        pos = ((d[m] == "S") | (ind[m] == "IS")).mean(); neg = ((d[m] == "C") | (ind[m] == "IC")).mean(); rows.append(dict(entity=e, n=int(m.sum()), agree=float(pos), disagree=float(neg), untrained=float(acc["untrained"][m].mean()), trained=float(acc["trained"][m].mean())))
    cf = np.array([r["agree"] - r["disagree"] for r in rows]); tr = np.array([r["trained"] for r in rows]); un = np.array([r["untrained"] for r in rows])
    res["per_entity"] = dict(entities=len(rows), spearman_conformity_vs_trained_accuracy=round(float(spearmanr(cf, tr)[0]), 2), spearman_conformity_vs_gain=round(float(spearmanr(cf, tr - un)[0]), 2), spearman_conformity_vs_untrained=round(float(spearmanr(cf, un)[0]), 2),
                             r2_trained_on_conformity=round(float(np.corrcoef(cf, tr)[0, 1] ** 2), 2), disagree_share_range=[round(float(min(r["disagree"] for r in rows)), 2), round(float(max(r["disagree"] for r in rows)), 2)], rows=rows)
    print("  per entity:", {k: v for k, v in res["per_entity"].items() if k != "rows"})
    for r in sorted(rows, key=lambda r: r["agree"] - r["disagree"])[:6] + sorted(rows, key=lambda r: r["agree"] - r["disagree"])[-4:]:
        print(f"     {r['entity'][:30]:30s} n {r['n']:4d} agrees {100*r['agree']:5.1f}% disagrees {100*r['disagree']:5.1f}% | accuracy {100*r['untrained']:5.1f} -> {100*r['trained']:5.1f}")
    OUT[u] = res
json.dump(OUT, open(X.H + "out/xp_inherit_full.json", "w"), indent=1)
