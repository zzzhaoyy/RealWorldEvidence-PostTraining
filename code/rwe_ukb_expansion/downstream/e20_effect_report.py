#!/usr/bin/env python3
"""Report on the single-effect questions (e10_effect_questions.py): unseen entities, answers verified in the held-out regions.
For every model with out/eff_<name>.json:
  three-option accuracy per family, against two references that know nothing about the entity
     'commonest of the family'   commonest answer of that family among the training questions
     'commonest for the target'  commonest answer for the same target (measurement / biomarker / diagnosis) over the TRAINING entities
  forced choice between the first two options on the questions whose true answer is one of them (higher against lower; more against less than twice); chance 50%
  paired differences with 95% intervals (bootstrap over clusters of related entities)
Usage: python e20_effect_report.py [val|test]  ->  effect_report_<split>.txt"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; SP = sys.argv[1] if len(sys.argv) > 1 else "test"
S = [x for x in json.load(open(HERE + "suite_eff.json")) if x["set"] == "eff_" + SP]; REF = json.load(open(HERE + "out/eff_refs.json")); lines = []
def L(s=""): print(s); lines.append(s)
NAME = [("base", "untrained 7B"), ("cpt2139", "CPT only"), ("div_K1_C2D", "1,800 q, C2D comparisons only"), ("div_K1_C2B", "1,800 q, C2B comparisons only"), ("div_K1_B2C", "1,800 q, B2C comparisons only"), ("div_K7_all", "1,800 q, 7 families (600 W + 1,200 X)"),
        ("div_F_WX", "1,800 comparison q (900 W + 900 X)"), ("div_F_WXE", "600 W + 600 X + 600 single-effect"), ("div_F_E", "1,709 single-effect q only"), ("mimic_only", "SFT, MIMIC only"), ("ukb_only", "SFT, UK Biobank only"),
        ("sft_s0", "SFT 9.6k comparisons, seed 0"), ("sft_s1", "SFT 9.6k comparisons, seed 1"), ("sft_all", "SFT 19.6k comparisons"), ("sft_max", "SFT 24.4k (+ subgroup form)"), ("rl_v2", "SFT 9.6k -> RL"), ("sft_plusE", "SFT 9.6k + single-effect q"),
        ("base14", "untrained 14B"), ("sft14", "SFT 9.6k, 14B"), ("base_q3", "untrained Qwen3-14B"), ("sft_q3", "SFT 9.6k, Qwen3-14B")]
P, SC = {}, {}
for a, _ in NAME:
    f = HERE + f"out/eff_{a}.json"
    if os.path.exists(f): d = json.load(open(f)); P[a] = dict(zip(d["ids"], d["pred"])); SC[a] = dict(zip(d["ids"], d["s0"]))
FAMS = [("C2D", "C2D size"), ("C2B", "C2B sign"), ("B2C", "B2C sign"), ("R2B", "R2B sign")]; g = np.array([x["gold"] for x in S]); fam = np.array([x["meta"]["family"] for x in S])
def boot(m, v, n=3000):
    idx = np.where(m)[0]; cl = [S[i]["meta"]["cluster"] for i in idx]; names = sorted(set(cl)); ix = np.array([names.index(c) for c in cl]); rng = np.random.default_rng(0); out = []; vv = v[idx]
    for _ in range(n):
        w = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))[ix].astype(float)
        if w.sum(): out.append((w * vv).sum() / w.sum())
    return f"{100 * vv.mean():+.1f} [{100 * np.percentile(out, 2.5):+.1f}, {100 * np.percentile(out, 97.5):+.1f}]"
ok = lambda a: (np.array([P[a][x["id"]] for x in S]) == g).astype(float); rfam = (np.array([REF[x["id"]]["family"] for x in S]) == g).astype(float); rtgt = (np.array([REF[x["id"]]["target"] for x in S]) == g).astype(float)
L(f"SINGLE-EFFECT QUESTIONS, {SP} entities (unseen in training): {len(S)} questions, {len({x['meta']['pid'] for x in S})} entities")
L("  C2D size: rate of a new diagnosis more than twice / raised but less than twice / not clearly raised.  C2B, B2C, R2B sign: higher / lower / no clear difference.")
L("\n1. THREE-OPTION ACCURACY (%)"); L(f"  {'':40s}{'all':>7s}" + "".join(f"{n:>10s}" for _, n in FAMS))
L(f"  {'questions':40s}{len(S):7d}" + "".join(f"{int((fam == f).sum()):10d}" for f, _ in FAMS)); L(f"  {'true answer = third option (%)':40s}{100 * (g == 2).mean():7.1f}" + "".join(f"{100 * (g[fam == f] == 2).mean():10.1f}" for f, _ in FAMS))
for nm, v in [("commonest of the family", rfam), ("commonest for the target", rtgt)] + [(n, ok(a)) for a, n in NAME if a in P]: L(f"  {nm:40s}{100 * v.mean():7.1f}" + "".join(f"{100 * v[fam == f].mean():10.1f}" for f, _ in FAMS))
dirq = g != 2
def fc(a): return np.array([float(int(np.argmax(SC[a][x["id"]][:2])) == x["gold"]) for x in S])
tfc = np.array([float(REF[x["id"]]["target"] == x["gold"]) if REF[x["id"]]["target"] != 2 else 0.5 for x in S])      # the target reference in forced choice: its answer, or a coin when it says the third option
L("\n2. FORCED CHOICE between the first two options, questions whose true answer is one of them (chance 50%). Single option order as stored.")
L(f"  {'':40s}{'all':>7s}" + "".join(f"{n:>10s}" for _, n in FAMS)); L(f"  {'questions':40s}{int(dirq.sum()):7d}" + "".join(f"{int((dirq & (fam == f)).sum()):10d}" for f, _ in FAMS))
L(f"  {'commonest for the target (coin if none)':40s}{100 * tfc[dirq].mean():7.1f}" + "".join(f"{100 * tfc[dirq & (fam == f)].mean():10.1f}" for f, _ in FAMS))
for a, n in NAME:
    if a in SC: v = fc(a); L(f"  {n:40s}{100 * v[dirq].mean():7.1f}" + "".join(f"{100 * v[dirq & (fam == f)].mean():10.1f}" for f, _ in FAMS))
L("\n3. PAIRED DIFFERENCES (percentage points, 95% interval over clusters of related entities)")
allm = np.ones(len(S), bool)
for a, b in (("sft_s0", "base"), ("sft_all", "base"), ("sft_s0", "TARGET"), ("sft_all", "TARGET"), ("div_F_WX", "base"), ("div_F_WXE", "div_F_WX"), ("div_F_E", "div_F_WX"), ("div_F_WXE", "TARGET"), ("sft_plusE", "sft_s0"), ("sft_plusE", "TARGET"), ("rl_v2", "sft_s0"), ("sft14", "base14"), ("sft_q3", "base_q3")):
    if a not in P or (b != "TARGET" and b not in P): continue
    d3 = ok(a) - (rtgt if b == "TARGET" else ok(b)); df = fc(a) - (tfc if b == "TARGET" else fc(b)); nb = "commonest for the target" if b == "TARGET" else dict(NAME)[b]
    L(f"  {dict(NAME)[a]}  minus  {nb}:"); L(f"      three options: all {boot(allm, d3)} | " + " | ".join(f"{n} {boot(fam == f, d3)}" for f, n in FAMS)); L(f"      forced choice: all {boot(dirq, df)} | " + " | ".join(f"{n} {boot(dirq & (fam == f), df)}" for f, n in FAMS if (dirq & (fam == f)).sum() >= 20))
open(HERE + f"effect_report_{SP}.txt", "w").write("\n".join(lines) + "\n")
