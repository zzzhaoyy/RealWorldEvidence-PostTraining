#!/usr/bin/env python3
"""Context questions: does a model know WHEN the group of people changes the answer? (2026-12-18, exploratory, after a request for an AUC-like score)
A pair is the same question inside the two groups of one grouping variable. In a FLIP pair the two verified answers differ, in a STABLE pair they are the same.
  changed|flip / changed|stable   share of pairs in which the model gives two different answers
  when (binary)                   chance that a flip pair is 'changed' more than a stable pair = 50 + (changed|flip - changed|stable) / 2. 50 = the model changes its
                                  answer as often where the cohort answer does not change as where it does. Always the same answer = 50, always a different answer = 50.
  when (graded)                   the same with a graded change score for models with option scores: total variation distance between the two answer distributions
  right|changed flip              among flip pairs the model changed, share with both questions right (does it change in the right direction)
Intervals: entity clusters resampled jointly over both banks, 2,000 draws.
Usage: python cx24_when_auc.py --runs sonnet,haiku,rule2,base7,cp50,ct50 [--flip suite_cx.json --stable suite_cx_stable.json --fp cx --sp cs --out cx_when]"""
import argparse, collections, json, os
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; B = os.path.dirname(H.rstrip("/")) + "/"
ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--flip", default="suite_cx.json"); ap.add_argument("--stable", default="suite_cx_stable.json")
ap.add_argument("--fp", default="cx"); ap.add_argument("--sp", default="cs"); ap.add_argument("--resdir", default=B + "drugbench/out/"); ap.add_argument("--out", default="cx_when"); a = ap.parse_args()
PAIRF = ("pick3", "cmp", "size", "evid", "mod"); rng = np.random.default_rng(0)
def soft(s):
    v = np.array(s, float); v = np.exp(v - v.max()); return v / v.sum()
def pairs(suite, R):
    """list of (cluster, changed 0/1, graded change or nan, both right 0/1, form)"""
    P = collections.defaultdict(dict); out = []
    for x in json.load(open(H + suite)):
        m = x["meta"]
        if m["form"] in PAIRF: P[m["pair"]][m["group"]] = x
    for p, v in sorted(P.items()):
        if len(v) != 2 or v[0]["id"] not in R or v[1]["id"] not in R: continue
        r0, r1 = R[v[0]["id"]], R[v[1]["id"]]; g = np.nan
        if "s" in r0 and "s" in r1 and len(r0["s"]) == len(r1["s"]): g = 0.5 * float(np.abs(soft(r0["s"]) - soft(r1["s"])).sum())
        out.append((v[0]["meta"]["cluster"], float(r0["pred"] != r1["pred"]), g, float(r0["pred"] == v[0]["gold"] and r1["pred"] == v[1]["gold"]), v[0]["meta"]["form"]))
    return out
def load(pre, run):
    f = a.resdir + f"{pre}_{run}.json"; return json.load(open(f))["res"] if os.path.exists(f) else None
def auc(pos, neg, wp, wn):
    """weighted chance that a positive scores above a negative (ties one half)"""
    if wp.sum() == 0 or wn.sum() == 0: return np.nan
    o = np.argsort(np.r_[pos, neg], kind="stable"); s = np.r_[pos, neg][o]; w = np.r_[wp, np.zeros(len(neg))][o]; u = np.r_[np.zeros(len(pos)), wn][o]
    num = 0.0; i = 0; below = 0.0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]: j += 1
        num += w[i:j].sum() * (below + 0.5 * u[i:j].sum()); below += u[i:j].sum(); i = j
    return num / (wp.sum() * wn.sum())
runs = a.runs.split(","); OUT = {}; md = [f"# Does the model know when the group changes the answer ({a.flip} against {a.stable}, held-out entities)", "",
    "| run | changed, flip pairs | changed, stable pairs | when (binary, 50 = no better than chance) | when (graded) | both right among changed flip pairs |", "|---|---|---|---|---|---|"]
for r in runs:
    Rf, Rs = load(a.fp, r), load(a.sp, r)
    if not Rf or not Rs: continue
    F = pairs(a.flip, Rf); S = pairs(a.stable, Rs); CL = sorted({c for c, *_ in F + S}); IX = {c: i for i, c in enumerate(CL)}
    fc = np.array([IX[c] for c, *_ in F]); sc = np.array([IX[c] for c, *_ in S]); fch = np.array([x[1] for x in F]); sch = np.array([x[1] for x in S]); fg = np.array([x[2] for x in F]); sg = np.array([x[2] for x in S]); fr = np.array([x[3] for x in F])
    def stats(wf, ws):
        cf = (wf * fch).sum() / wf.sum(); cs = (ws * sch).sum() / ws.sum(); d = dict(cf=100 * cf, cs=100 * cs, when=100 * (0.5 + (cf - cs) / 2), right=100 * (wf * fch * fr).sum() / max((wf * fch).sum(), 1e-9))
        d["graded"] = 100 * auc(fg, sg, wf, ws) if not (np.isnan(fg).any() or np.isnan(sg).any()) else np.nan; return d
    pt = stats(np.ones(len(F)), np.ones(len(S))); bs = []
    for _ in range(2000):
        m = np.bincount(rng.integers(0, len(CL), len(CL)), minlength=len(CL)).astype(float); bs.append(stats(m[fc], m[sc]))
    row = {k: [round(float(pt[k]), 1)] + ([round(float(np.nanpercentile([b[k] for b in bs], q)), 1) for q in (2.5, 97.5)] if not np.isnan(pt[k]) else [None, None]) for k in pt}
    row["n_flip"], row["n_stable"] = len(F), len(S); OUT[r] = row
    f = lambda k: "-" if row[k][1] is None else f"{row[k][0]} [{row[k][1]}, {row[k][2]}]"
    md.append(f"| {r} | {f('cf')} | {f('cs')} | {f('when')} | {f('graded')} | {f('right')} |")
json.dump(OUT, open(H + f"out/{a.out}.json", "w"), indent=1); open(H + f"out/{a.out}.md", "w").write("\n".join(md) + "\n"); print("\n".join(md))
