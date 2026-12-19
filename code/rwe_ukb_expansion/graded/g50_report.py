#!/usr/bin/env python3
"""Graded-reward experiments: table of all evaluated arms on UNSEEN entities and paired differences with 95% intervals (bootstrap over clusters of related entities).
Columns: number score on the test / validation entities (100 exact, about 50 = always the family median), by family on test, three-of-ten list score, and the comparison
questions answered from two numbers (forced choice; within = one entity two targets, cross = one target two entities).
Usage: python g50_report.py [reference arm for the differences, default rl2]  ->  graded/report.txt"""
import json, sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, HERE); import gcommon as C
REF = sys.argv[1] if len(sys.argv) > 1 else "rl2"; lines = []
def L(s=""): print(s); lines.append(s)
NAME = [("base", "untrained 7B"), ("sft", "SFT on the SFT half (start of rl2)"), ("ctl2", "start -> supervised on the RL set, lr 1e-5"), ("ctl2hi", "start -> supervised on the RL set, lr 1e-4"), ("ctl_prec", "start -> supervised, precise RL half only"),
        ("sft_all2", "SFT on everything (start of rl_top)"), ("rl2", "start -> graded RL (rl2)"), ("rl2s1", "start -> graded RL, seed 1"), ("rl3_step100", "graded RL lr 3e-5, step 100"), ("rl3", "graded RL lr 3e-5, 200 steps"),
        ("top_ctl", "SFT-all -> supervised again, lr 2e-5"), ("top_ctlhi", "SFT-all -> supervised again, lr 1e-4"), ("alld", "ALL DESIGNS in one model (start of alld_rl)"), ("alld_ctl", "all designs -> supervised on numbers, lr 1e-5"), ("alld_rl", "all designs -> graded RL, 50 steps"), ("rl_top_step50", "SFT-all -> graded RL, step 50"), ("top_ctl1", "SFT-all -> supervised again, lr 1e-5"), ("rl_top_b_step50", "SFT-all -> RL lr 1e-5, seed 0, step 50"), ("rl_top_b", "SFT-all -> RL lr 1e-5, seed 0, step 100"), ("rl_top_c_step50", "SFT-all -> RL lr 1e-5, seed 1, step 50"), ("rl_top_c", "SFT-all -> RL lr 1e-5, seed 1, step 100"), ("rl_top", "SFT-all -> graded RL, step 100 (unstable)"), ("rl_top_s1", "SFT-all -> graded RL, 50 steps, seed 1"), ("rl_top_s2", "SFT-all -> graded RL, 50 steps, seed 2"), ("rl_top_lo_step50", "SFT-all -> graded RL lr 1e-5, step 50"), ("rl_top_lo", "SFT-all -> graded RL lr 1e-5, 100 steps"), ("top_ctl_s1", "SFT-all -> supervised again, seed 1"), ("top_ctl_s2", "SFT-all -> supervised again, seed 2")]
R = {a: json.load(open(HERE + f"out/{a}.json")) for a, _ in NAME if os.path.exists(HERE + f"out/{a}.json")}; arms = [a for a, _ in NAME if a in R]; NM = dict(NAME)
def boot(cl, v, n=4000):
    names = sorted({c for cs in cl for c in cs}); ix = {c: k for k, c in enumerate(names)}; K = max(len(c) for c in cl); M = np.full((len(cl), K), len(names))
    for r, cs in enumerate(cl): M[r, :len(cs)] = [ix[c] for c in cs]
    rng = np.random.default_rng(0); out = []
    for _ in range(n):
        m = np.append(np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)), 1); w = m[M].prod(1).astype(float)
        if w.sum(): out.append((w * v).sum() / w.sum())
    return f"{v.mean():+.1f} [{np.percentile(out, 2.5):+.1f}, {np.percentile(out, 97.5):+.1f}]"
num = {sp: json.load(open(HERE + f"num_{sp}.json")) for sp in ("test", "val")}; lst = json.load(open(HERE + "list_test.json")); FAM = ("C2D", "B2C", "C2B", "R2B")
sc = {a: {sp: np.array([100 * (C.score_num(R[a]["replies"][r["id"]], r["gold"], r["fam"], r["scale"]) or 0.0) for r in num[sp]]) for sp in num} for a in arms}
ls = {a: np.array([100 * (C.score_list(R[a]["replies"][r["id"]], r["gains"], r["best"]) or 0.0) for r in lst]) for a in arms}
dv = {a: {f: np.array([100 * d["ok"] for d in R[a]["derived"] if d["form"] == f]) for f in ("within", "cross")} for a in arms}
typ = {sp: np.array([100 * max(0.0, 1 - abs(r["typical"] - r["gold"]) / C.TOL[r["fam"]]) for r in num[sp]]) for sp in num}; d0 = R[arms[0]]["derived"]
L("GRADED-REWARD EXPERIMENTS, unseen entities"); L(f"  {'':44s}{'num test':>9s}{'num val':>9s}" + "".join(f"{f:>7s}" for f in FAM) + f"{'lists':>8s}{'cmp W':>8s}{'cmp X':>8s}")
L(f"  {'entity-blind typical value':44s}{typ['test'].mean():9.1f}{typ['val'].mean():9.1f}" + "".join(f"{typ['test'][[r['fam'] == f for r in num['test']]].mean():7.1f}" for f in FAM) + f"{100 * np.mean([sum(r['gains'][i] for i in r['typical_pick']) / sum(r['gains'][i] for i in r['best']) for r in lst]):8.1f}{100 * np.mean([d['typical_ok'] for d in d0 if d['form'] == 'within']):8.1f}{100 * np.mean([d['typical_ok'] for d in d0 if d['form'] == 'cross']):8.1f}")
for a in arms: L(f"  {NM[a]:44s}{sc[a]['test'].mean():9.1f}{sc[a]['val'].mean():9.1f}" + "".join(f"{sc[a]['test'][[r['fam'] == f for r in num['test']]].mean():7.1f}" for f in FAM) + f"{ls[a].mean():8.1f}{dv[a]['within'].mean():8.1f}{dv[a]['cross'].mean():8.1f}")
cl = {sp: [[r["cluster"]] for r in num[sp]] for sp in num}; clc = {f: [[d["cluster"]] + ([d["cluster_b"]] if d.get("cluster_b") else []) for d in d0 if d["form"] == f] for f in ("within", "cross")}
def diff(a, b): return f"num test {boot(cl['test'], sc[a]['test'] - sc[b]['test'])} | num val {boot(cl['val'], sc[a]['val'] - sc[b]['val'])} | cmp within {boot(clc['within'], dv[a]['within'] - dv[b]['within'])} | cmp cross {boot(clc['cross'], dv[a]['cross'] - dv[b]['cross'])}"
L("\nPAIRED DIFFERENCES")
for a, bs in (("rl2", ("sft", "ctl2", "ctl2hi", "ctl_prec", "sft_all2")), ("rl2s1", ("sft", "ctl2", "ctl2hi", "sft_all2", "rl2")), ("rl3_step100", ("sft", "ctl2hi", "sft_all2", "rl2")), ("rl3", ("sft", "ctl2hi", "sft_all2", "rl2")), ("rl_top_step50", ("sft_all2", "top_ctl", "top_ctlhi", "rl2")), ("rl_top_b", ("sft_all2", "top_ctl1", "top_ctl", "top_ctlhi")), ("rl_top_c", ("sft_all2", "top_ctl1", "top_ctl", "top_ctlhi")), ("rl_top_b_step50", ("sft_all2", "top_ctl")), ("rl_top_c_step50", ("sft_all2", "top_ctl")), ("rl_top", ("sft_all2", "top_ctl", "top_ctlhi", "rl2")), ("rl_top_s1", ("sft_all2", "top_ctl", "top_ctl_s1", "top_ctlhi")), ("rl_top_s2", ("sft_all2", "top_ctl", "top_ctl_s2", "top_ctlhi")), ("rl_top_lo_step50", ("sft_all2", "top_ctl", "top_ctlhi")), ("rl_top_lo", ("sft_all2", "top_ctl", "top_ctlhi")), ("top_ctl_s1", ("sft_all2",)), ("top_ctl_s2", ("sft_all2",)), ("sft_all2", ("sft",)), ("alld_rl", ("alld", "alld_ctl")), ("alld_ctl", ("alld",)), ("top_ctlhi", ("sft_all2",))):
    if a not in arms: continue
    for b in bs:
        if b in arms: L(f"  {NM[a]}  minus  {NM[b]}:"); L("      " + diff(a, b))
open(HERE + "report.txt", "w").write("\n".join(lines) + "\n")
