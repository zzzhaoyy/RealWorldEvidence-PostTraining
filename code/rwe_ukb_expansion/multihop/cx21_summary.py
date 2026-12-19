#!/usr/bin/env python3
"""Context questions: one compact table per run over the flip bank (suite_cx.json, the two groups have different verified answers) and the stable bank
(suite_cx_stable.json, the same verified answer in both groups). Held-out entities only.
  flip item / flip pair      accuracy over single questions / both questions of a pair right (a group-blind answer: at most 50 / 0)
  flip same                  share of flip pairs answered the same in both groups (the model did not use the group)
  stable pair / stable same  both questions right / answered the same in both groups (a model that always gives different answers: 0)
  balanced                   mean of flip pair and stable pair accuracy
  where                      'in which group does the cohort show it', accuracy (commonest answer 50)
Intervals: entity clusters resampled jointly over both banks, 2,000 draws. Differences are paired by pair.
Usage: python cx21_summary.py --runs sonnet,haiku,base7,pool7,cp50,ct50 [--base cp50] [--flip suite_cx.json --stable suite_cx_stable.json --fp cx --sp cs]  ->  out/cx_summary.json, .md"""
import argparse, collections, json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; B = os.path.dirname(H.rstrip("/")) + "/"
ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--base", default=""); ap.add_argument("--flip", default="suite_cx.json"); ap.add_argument("--stable", default="suite_cx_stable.json")
ap.add_argument("--fp", default="cx"); ap.add_argument("--sp", default="cs"); ap.add_argument("--resdir", default=B + "drugbench/out/"); ap.add_argument("--out", default="cx_summary"); a = ap.parse_args()
PAIRF = ("pick3", "cmp", "size", "evid", "mod"); rng = np.random.default_rng(0)
def units(suite, R):
    """list of (cluster, kind, values) for the pairs and 'where' items of one suite"""
    S = json.load(open(H + suite)); P = collections.defaultdict(dict); out = []
    for x in S:
        m = x["meta"]
        if m["form"] in PAIRF: P[m["pair"]][m["group"]] = x
        elif m["form"] == "where" and x["id"] in R: out.append((m["cluster"], "where", dict(acc=float(R[x["id"]]["pred"] == x["gold"]))))
    for p, v in P.items():
        if len(v) != 2 or v[0]["id"] not in R or v[1]["id"] not in R: continue
        p0, p1 = R[v[0]["id"]]["pred"], R[v[1]["id"]]["pred"]; r0, r1 = float(p0 == v[0]["gold"]), float(p1 == v[1]["gold"])
        out.append((v[0]["meta"]["cluster"], "pair", dict(item=(r0 + r1) / 2, pair=r0 * r1, same=float(p0 == p1), key=p, form=v[0]["meta"]["form"])))
    return out
def load(pre, run):
    f = a.resdir + f"{pre}_{run}.json"; return json.load(open(f))["res"] if os.path.exists(f) else None
runs = a.runs.split(","); U = {}
for r in runs:
    Rf, Rs = load(a.fp, r), load(a.sp, r); U[r] = dict(flip=units(a.flip, Rf) if Rf else [], stable=units(a.stable, Rs) if Rs else [])
CL = sorted({c for r in runs for k in ("flip", "stable") for c, _, _ in U[r][k]}); IX = {c: i for i, c in enumerate(CL)}; DRAW = rng.integers(0, len(CL), (2000, len(CL)))
def agg(L, key, kind="pair", sub=None):
    """per-cluster sums and counts of one measure"""
    s = np.zeros(len(CL)); n = np.zeros(len(CL))
    for c, k, v in L:
        if k == kind and (sub is None or v.get("form") == sub): s[IX[c]] += v[key]; n[IX[c]] += 1
    return s, n
def stat(parts):
    """parts: list of (s, n) whose ratios are averaged (one part = a plain accuracy). -> [point, lo, hi, n]"""
    if any(n.sum() == 0 for _, n in parts): return None
    pt = np.mean([s.sum() / n.sum() for s, n in parts]); bs = np.mean([s[DRAW].sum(1) / np.maximum(n[DRAW].sum(1), 1) for s, n in parts], axis=0)
    return [round(100 * float(pt), 1), round(100 * float(np.percentile(bs, 2.5)), 1), round(100 * float(np.percentile(bs, 97.5)), 1), int(sum(n.sum() for _, n in parts))]
def dstat(pa, pb):
    if any(n.sum() == 0 for _, n in pa + pb): return None
    f = lambda parts, d=None: np.mean([(s.sum() / n.sum()) if d is None else (s[d].sum(1) / np.maximum(n[d].sum(1), 1)) for s, n in parts], axis=0)
    pt = f(pa) - f(pb); bs = f(pa, DRAW) - f(pb, DRAW); return [round(100 * float(pt), 1), round(100 * float(np.percentile(bs, 2.5)), 1), round(100 * float(np.percentile(bs, 97.5)), 1)]
COLS = [("flip item", lambda u: [agg(u["flip"], "item")]), ("flip pair", lambda u: [agg(u["flip"], "pair")]), ("flip same", lambda u: [agg(u["flip"], "same")]), ("stable pair", lambda u: [agg(u["stable"], "pair")]),
        ("stable same", lambda u: [agg(u["stable"], "same")]), ("balanced", lambda u: [agg(u["flip"], "pair"), agg(u["stable"], "pair")]), ("where", lambda u: [agg(u["flip"], "acc", "where")])]
COLS += [(f"flip pair {f}", (lambda u, f=f: [agg(u["flip"], "pair", sub=f)])) for f in PAIRF if any(v.get("form") == f for _, _, v in U[runs[0]]["flip"])]
COLS += [(f"stable pair {f}", (lambda u, f=f: [agg(u["stable"], "pair", sub=f)])) for f in PAIRF if any(v.get("form") == f for _, _, v in U[runs[0]]["stable"])]
OUT = dict(runs={}, diff={}, base=a.base, clusters=len(CL)); md = [f"# Context questions, held-out entities ({a.flip} and {a.stable}), {len(CL)} entity clusters", "", "| run | " + " | ".join(c for c, _ in COLS[:7]) + " |", "|---|" + "---|" * 7]
for r in runs:
    OUT["runs"][r] = {c: stat(f(U[r])) for c, f in COLS}; md.append(f"| {r} | " + " | ".join((f"{OUT['runs'][r][c][0]} [{OUT['runs'][r][c][1]}, {OUT['runs'][r][c][2]}]" if OUT["runs"][r][c] else "-") for c, _ in COLS[:7]) + " |")
if a.base in runs:
    md += ["", f"Differences against {a.base}", "", "| run | " + " | ".join(c for c, _ in COLS[:7]) + " |", "|---|" + "---|" * 7]
    for r in runs:
        if r == a.base: continue
        OUT["diff"][r] = {c: dstat(f(U[r]), f(U[a.base])) for c, f in COLS}; md.append(f"| {r} minus {a.base} | " + " | ".join((f"{OUT['diff'][r][c][0]:+.1f} [{OUT['diff'][r][c][1]:+.1f}, {OUT['diff'][r][c][2]:+.1f}]" if OUT["diff"][r][c] else "-") for c, _ in COLS[:7]) + " |")
md += ["", "By form (pair accuracy)", "", "| run | " + " | ".join(c for c, _ in COLS[7:]) + " |", "|---|" + "---|" * len(COLS[7:])]
for r in runs: md.append(f"| {r} | " + " | ".join((f"{OUT['runs'][r][c][0]} (n {OUT['runs'][r][c][3]})" if OUT["runs"][r][c] else "-") for c, _ in COLS[7:]) + " |")
json.dump(OUT, open(H + f"out/{a.out}.json", "w"), indent=1); open(H + f"out/{a.out}.md", "w").write("\n".join(md)); print("\n".join(md))
