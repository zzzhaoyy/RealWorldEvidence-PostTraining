#!/usr/bin/env python3
"""Downstream views that separate two things the three-option accuracy mixes together:
  (1) knowing WHEN to answer 'no clear difference'  - largely a property of the question family (77-86% of the risk-factor and variant questions have that answer), and
  (2) knowing WHICH of the two named options is larger - the knowledge about the entity.
Sections
  A  three-option accuracy by question family, against two references that know nothing about the entity:
       'commonest of the family'  the commonest answer of that family among the training questions
       'target statistics'        the classifier of the KG-bridge report (typical effect of each target over the training entities; out/kgx/pred_mf_blind__*)
  B  FORCED CHOICE between the two named options (the score of 'no clear difference' is ignored) on the questions whose true answer is a direction; chance is 50%.
     Uses the stored letter scores of the original option order (d10_eval.py stores one order).
  C  forced choice by question family
  D  the question-diversity arms in forced choice (replicates r1 / r2 / s1 are averaged with the first run when they exist)
  E  confidence: does the model know when it is right? (area under the curve of confidence against correctness; accuracy on the most confident half)
All test entities are unseen in training. Intervals: bootstrap over clusters of related entities. No patient data.
Usage: python d23_direction.py  ->  direction.txt, out/direction.json"""
import json, os, sys, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"
S = json.load(open(HERE + "suite.json")); ID = {x["id"]: x for x in S}; man = json.load(open(HERE + "train/manifest.json")); lines = []; J = {}
def L(s=""): print(s); lines.append(s)
NAME = dict(base="untrained 7B", base14="untrained 14B", cpt2139="CPT only", ukb_only="SFT, UK Biobank only", mimic_only="SFT, MIMIC only", sft_s0="SFT 9.6k, seed 0", sft_s1="SFT 9.6k, seed 1", cpt_sft_s0="CPT -> SFT 9.6k",
            sft_perm="SFT 9.6k, options shuffled", sft_mix="SFT 9.6k + 1k medical QA", sft_all="SFT 19.6k", sft_max="SFT 24.4k (+ subgroup form)", sft_hard="SFT 9.6k -> supervised on the RL set", rl_v2="SFT 9.6k -> RL",
            rl_v2_s1="SFT 9.6k (seed 1) -> RL", rl_long200="SFT 9.6k -> RL, 200 steps", rl_long250="SFT 9.6k -> RL, 250 steps", sft14="SFT 9.6k, 14B", base_q3="untrained Qwen3-14B", sft_q3="SFT 9.6k, Qwen3-14B", sft_alld="SFT every design (15.1k)", sft_plusE="SFT 9.6k + single-effect q")
PR, SC = {}, {}
for f in sorted(os.listdir(HERE + "out")):
    if not f.endswith(".json"): continue
    d = json.load(open(HERE + "out/" + f))
    if isinstance(d, dict) and "s0" in d and "ids" in d: a = f[:-5]; PR[a] = dict(zip(d["ids"], d["pred"])); SC[a] = dict(zip(d["ids"], d["s0"]))
FULL = [a for a in NAME if a in PR]
COMP = {"sft_mean": ["sft_s0", "sft_s1"]}; NAME["sft_mean"] = "SFT 9.6k, mean of seeds 0 and 1"     # 2026-12-08: the main model as a two-seed mean (per-question correctness averaged)
def has(a): return a in SC or (a in COMP and all(b in SC for b in COMP[a]))
def cl(x):
    m = x["meta"]
    if "clusters" in m: cs = m["clusters"]
    elif x["set"].startswith("ukb_test"): cs = [m["cluster"]] + ([m["cluster_b"]] if "cluster_b" in m else [])
    else: cs = [x["id"]]
    return list(dict.fromkeys(str(c) for c in cs))
def boot(Q, v, n=3000):
    C = [cl(x) for x in Q]; names = sorted({c for cs in C for c in cs}); ix = {c: k for k, c in enumerate(names)}; K = max(len(c) for c in C); M = np.full((len(Q), K), len(names))
    for r, cs in enumerate(C): M[r, :len(cs)] = [ix[c] for c in cs]
    rng = np.random.default_rng(0); out = []
    for _ in range(n):
        m = np.append(np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)), 1); w = m[M].prod(1).astype(float)
        if w.sum(): out.append((w * v).sum() / w.sum())
    return 100 * float(v.mean()), 100 * float(np.percentile(out, 2.5)), 100 * float(np.percentile(out, 97.5))
fmt = lambda t: f"{t[0]:+.1f} [{t[1]:+.1f}, {t[2]:+.1f}]"
U = [x for x in S if x["set"].startswith("ukb_test")]; FAMS = ["C2D", "C2B", "B2C", "R2B", "G2B", "G2D", "G2C"]
# ---------- A
REF = {"blind": {}}
for form in ("within", "cross"):
    p = json.load(open(D + f"out/kgx/pred_mf_blind__mf__{form}__test.json")); REF["blind"].update({f"ukb|test|{form}|{q}": int(v) for q, v in zip(p["qids"], p["pred"])})
cnt = collections.defaultdict(collections.Counter)
for r in json.load(open(HERE + "train/sft_max.json")):
    if r["cohort"] == "ukb" and r["form"] in ("within", "cross"): cnt[(r["form"], r["family"])][r["gold"]] += 1
REF["famprior"] = {x["id"]: cnt[(x["set"].split("_")[-1], x["meta"]["family"])].most_common(1)[0][0] for x in U}
def acc3(P, Q): return 100 * np.mean([P[x["id"]] == x["gold"] for x in Q]) if Q else float("nan")
L("A. THREE-OPTION ACCURACY BY QUESTION FAMILY (UK Biobank, unseen entities) against references that know nothing about the entity")
L("   families: C2D condition -> later diagnoses | C2B condition -> biomarker levels | B2C biomarker -> later conditions | R2B drug class -> biomarker change | G2B / G2D / G2C variant -> biomarker / diagnosis / condition")
for form, lab in (("within", "one entity, two targets"), ("cross", "one target, two entities")):
    Q = [x for x in U if x["set"].endswith(form)]; L(f"\n  [{lab}]  {len(Q)} questions"); L(f"  {'':38s}{'all':>7s}" + "".join(f"{f:>8s}" for f in FAMS) + f"{'| true direction':>17s}{'true none':>11s}")
    L(f"  {'questions':38s}{len(Q):7d}" + "".join(f"{sum(x['meta']['family'] == f for x in Q):8d}" for f in FAMS) + f"{sum(x['gold'] != 2 for x in Q):17d}{sum(x['gold'] == 2 for x in Q):11d}")
    L(f"  {'share whose true answer is none (%)':38s}{100 * np.mean([x['gold'] == 2 for x in Q]):7.1f}" + "".join(f"{100 * np.mean([x['gold'] == 2 for x in Q if x['meta']['family'] == f]):8.1f}" for f in FAMS))
    for nm, P in [("commonest of the family", REF["famprior"]), ("target statistics, no LLM", REF["blind"])] + [(NAME[a], PR[a]) for a in FULL]:
        L(f"  {nm:38s}{acc3(P, Q):7.1f}" + "".join(f"{acc3(P, [x for x in Q if x['meta']['family'] == f]):8.1f}" for f in FAMS) + f"{acc3(P, [x for x in Q if x['gold'] != 2]):17.1f}{acc3(P, [x for x in Q if x['gold'] == 2]):11.1f}")
    g = np.array([x["gold"] for x in Q]); ok = lambda P: (np.array([P[x["id"]] for x in Q]) == g).astype(float)
    for a in FULL:
        if a in ("sft_s0", "sft_all", "rl_v2", "base"): t = boot(Q, ok(PR[a]) - ok(REF["blind"])); J[f"A|{form}|{a}-blind"] = t; L(f"     {NAME[a]} minus target statistics: {fmt(t)}")
# ---------- B
SETS = [("UKB within", lambda x: x["set"] == "ukb_test_within"), ("UKB cross", lambda x: x["set"] == "ukb_test_cross"), ("MIMIC within", lambda x: x["set"] == "mimic_test_within"), ("MIMIC cross", lambda x: x["set"] == "mimic_test_cross")]
QS = {n: [x for x in S if f(x) and x["gold"] != 2] for n, f in SETS}
def fc(a, Q):
    if a in COMP: return np.mean([fc(b, Q) for b in COMP[a]], 0)
    R = SC[a]; return np.array([float(int(np.argmax(R[x["id"]][:2])) == x["gold"]) if x["id"] in R else np.nan for x in Q])
L("\nB. FORCED CHOICE between the two named options, questions whose true answer is a direction (chance 50%); all entities unseen")
L(f"  {'':38s}" + "".join(f"{n:>15s}" for n, _ in SETS)); L(f"  {'questions':38s}" + "".join(f"{len(QS[n]):15d}" for n, _ in SETS))
for a in FULL + list(COMP): v = {n: fc(a, QS[n]) for n, _ in SETS}; J[f"B|{a}"] = {n: 100 * float(np.nanmean(v[n])) for n in v}; L(f"  {NAME[a]:38s}" + "".join(f"{100 * np.nanmean(v[n]):15.1f}" for n, _ in SETS))
L("  paired differences:")
for a, b in (("sft_mean", "base"), ("sft_s0", "base"), ("sft_all", "base"), ("sft14", "base14"), ("sft_q3", "base_q3"), ("sft_alld", "base"), ("sft_alld", "sft_s0"), ("sft_s0", "base14"), ("sft_all", "sft_s0"), ("sft_s1", "sft_s0"), ("rl_v2", "sft_s0"), ("rl_v2_s1", "sft_s1"), ("rl_long250", "sft_s0"), ("sft_hard", "sft_s0"), ("rl_v2", "sft_hard"), ("rl_v2", "sft_all"), ("ukb_only", "base"), ("mimic_only", "base"), ("cpt2139", "base"), ("cpt_sft_s0", "sft_s0")):
    if has(a) and has(b): t = {n: boot(QS[n], fc(a, QS[n]) - fc(b, QS[n])) for n, _ in SETS}; J[f"B|{a}-{b}"] = t; L(f"    {NAME[a]}  minus  {NAME[b]}:  " + " | ".join(f"{n} {fmt(t[n])}" for n, _ in SETS))
# ---------- B2: a reference that knows nothing about the entity. One-entity form (one entity, two targets): pick the target whose effect is typically larger over the TRAINING entities
#             (median absolute effect of the target in the same family). Two-entity form (one target, two entities): no such rule exists, the reference is 50 by construction.
_t = collections.defaultdict(list); _T2 = json.load(open(D + "out/rl/table2.json")); _MG = json.load(open(D + "out/mimic/grid.json")); _MS = json.load(open(D + "out/mimic/split.json"))
for _p, _v in _T2.items():
    if _v["split"] == "train":
        for _c in _v["cands"]: _t[("ukb", _c["fam"], _c["target"])].append(abs(_c["d"]))
for _f in _MG:
    for _e in _MG[_f]:
        if _MS.get(_e, {}).get("split") == "train":
            for _g, _c in _MG[_f][_e].items():
                if isinstance(_c, dict) and _c.get("D"): _t[("mimic", _f, _g)].append(abs(_c["D"][0]))
TYPSIZE = {k: float(np.median(v)) for k, v in _t.items() if len(v) >= (1 if k[0] == "ukb" else 3)}
def rule(x):
    m = x["meta"]; co = "ukb" if x["set"].startswith("ukb") else "mimic"; a, b = TYPSIZE.get((co, m["family"], m["a"])), TYPSIZE.get((co, m["family"], m["b"]))
    return 0.5 if a is None or b is None or a == b else float((0 if a > b else 1) == x["gold"])
RW = {n: np.array([rule(x) for x in QS[n]]) for n in ("UKB within", "MIMIC within")}; J["B|rule"] = {n: 100 * float(RW[n].mean()) for n in RW}; J["B|rule_n"] = {n: [int((RW[n] == 1).sum()), int((RW[n] == 0).sum()), int((RW[n] == .5).sum())] for n in RW}
L("\nB2. REFERENCE WITHOUT THE ENTITY ('target rule'): in the one-entity form pick the target whose effect is typically larger over the training entities; in the two-entity form no such rule exists (50)")
L(f"  {'target rule, no model':38s}" + "".join((f"{J['B|rule'][n]:15.1f}" if n in RW else f"{50.0:15.1f}") for n, _ in SETS))
L(f"  one-entity questions on which the rule is right / wrong / undecided: " + " | ".join(f"{n} {J['B|rule_n'][n][0]} / {J['B|rule_n'][n][1]} / {J['B|rule_n'][n][2]}" for n in RW))
L(f"  {'forced choice of the model where':38s}" + "".join(f"{n + ': rule right':>26s}{'rule wrong':>12s}" for n in RW))
for a in FULL + list(COMP):
    r = {}
    for n in RW: v = fc(a, QS[n]); r[n] = [100 * float(np.nanmean(v[RW[n] == 1])), 100 * float(np.nanmean(v[RW[n] == 0]))]
    J[f"B|rule_split|{a}"] = r; L(f"  {NAME[a]:38s}" + "".join(f"{r[n][0]:26.1f}{r[n][1]:12.1f}" for n in RW))
for a in ("base", "sft_mean", "sft_s0", "sft_all", "ukb_only", "mimic_only", "sft_alld", "sft14", "sft_q3"):
    if has(a): t = {n: boot(QS[n], fc(a, QS[n]) - RW[n]) for n in RW}; J[f"B|{a}-rule"] = t; L(f"    {NAME[a]}  minus  target rule:  " + " | ".join(f"{n} {fmt(t[n])}" for n in RW))
for a, b in (("sft_mean", "base"), ("sft_s0", "base"), ("sft_all", "base"), ("ukb_only", "base"), ("mimic_only", "base")):   # the gain where the rule is wrong: what the rule cannot explain
    if has(a) and has(b): t = {n: boot([x for x, w in zip(QS[n], RW[n]) if w == 0], (fc(a, QS[n]) - fc(b, QS[n]))[RW[n] == 0]) for n in RW}; J[f"B|rulewrong|{a}-{b}"] = t; L(f"    where the rule is wrong, {NAME[a]}  minus  {NAME[b]}:  " + " | ".join(f"{n} {fmt(t[n])}" for n in RW))
# the model's ACTUAL three-option answer on the same split: forced choice hides 'no clear difference' answers, which are always wrong on these questions
L(f"  {'three-option answer of the model where':38s}" + "".join(f"{n + ': rule right':>26s}{'rule wrong':>12s}{'says none':>11s}" for n in RW))
def p3(a, Q, what):     # three-option answer: right (what='ok') or 'no clear difference' (what='none'); a composite run averages its members
    if a in COMP: return np.mean([p3(b, Q, what) for b in COMP[a]], 0)
    return np.array([(float(PR[a][x["id"]] == x["gold"]) if what == "ok" else float(PR[a][x["id"]] == 2)) if x["id"] in PR[a] else np.nan for x in Q])
for a in FULL + list(COMP):
    if a not in PR and a not in COMP: continue
    r = {}
    for n in RW:
        ok = p3(a, QS[n], "ok"); no = p3(a, QS[n], "none")
        r[n] = [100 * float(np.nanmean(ok[RW[n] == 1])), 100 * float(np.nanmean(ok[RW[n] == 0])), 100 * float(np.nanmean(no[RW[n] == 0]))]
    J[f"B|rule_3opt|{a}"] = r; L(f"  {NAME[a]:38s}" + "".join(f"{r[n][0]:26.1f}{r[n][1]:12.1f}{r[n][2]:11.1f}" for n in RW))
for a, b in (("sft_mean", "base"), ("sft_s0", "base"), ("ukb_only", "base"), ("mimic_only", "base")):
    if (a in PR or a in COMP) and b in PR:
        t = {}
        for n in RW:
            d = p3(a, QS[n], "ok") - p3(b, QS[n], "ok"); t[n] = boot([x for x, w in zip(QS[n], RW[n]) if w == 0], d[RW[n] == 0])
        J[f"B|rulewrong3|{a}-{b}"] = t; L(f"    where the rule is wrong, three-option answer, {NAME[a]}  minus  {NAME[b]}:  " + " | ".join(f"{n} {fmt(t[n])}" for n in RW))
# ---------- B3: the two-entity form (one target, two entities). No entity-blind rule exists here, but the gain could still be a single number per entity: 'this entity
# has large effects in general'. Oracle reference for that: which of the two entities has the larger effect on MOST OTHER targets of the same family (the asked target
# is left out; discovery-region estimates of the test entities themselves, so this is an upper bound on what a general-size scalar per entity can give, not a baseline
# a model could reach without knowing the entity). The questions where this reference is WRONG ask for something specific to the entity-target cell.
_EU = {p: collections.defaultdict(dict) for p in _T2}
for p, v in _T2.items():
    for c in v["cands"]: _EU[p][c["fam"]][c["target"]] = abs(c["d"])
def _eff(x, pid):
    m = x["meta"]
    if x["set"].startswith("ukb"): return _EU.get(pid, {}).get(m["family"], {})
    return {t: abs(c["D"][0]) for t, c in _MG.get(m["family"], {}).get(pid, {}).items() if isinstance(c, dict) and c.get("D")}
def size_rule(x):
    m = x["meta"]; a, b = _eff(x, m["pid"]), _eff(x, m["pid_b"]); T = [t for t in a if t in b and str(t) != str(m["target"])]
    if len(T) < 3: return np.nan
    w = np.mean([1.0 if a[t] > b[t] else (0.0 if a[t] < b[t] else 0.5) for t in T]); return 0.5 if w == 0.5 else float((0 if w > 0.5 else 1) == x["gold"])
SZ = {n: np.array([size_rule(x) for x in QS[n]]) for n in ("UKB cross", "MIMIC cross")}; J["B|size"] = {n: 100 * float(np.nanmean(SZ[n])) for n in SZ}; J["B|size_n"] = {n: [int((SZ[n] == 1).sum()), int((SZ[n] == 0).sum()), int((SZ[n] == .5).sum()), int(np.isnan(SZ[n]).sum())] for n in SZ}
L("\nB3. TWO-ENTITY FORM: is the gain only 'this entity has large effects in general'? Oracle reference: the entity with the larger effect on most OTHER targets of the family")
L(f"  entity-size reference (oracle):  " + " | ".join(f"{n} {J['B|size'][n]:.1f}  (right {J['B|size_n'][n][0]}, wrong {J['B|size_n'][n][1]}, tie {J['B|size_n'][n][2]}, fewer than 3 shared targets {J['B|size_n'][n][3]})" for n in SZ))
L(f"  {'forced choice of the model where':38s}" + "".join(f"{n + ': size right':>26s}{'size wrong':>12s}" for n in SZ))
for a in FULL:
    r = {}
    for n in SZ: v = fc(a, QS[n]); r[n] = [100 * float(np.nanmean(v[SZ[n] == 1])), 100 * float(np.nanmean(v[SZ[n] == 0]))]
    J[f"B|size_split|{a}"] = r; L(f"  {NAME[a]:38s}" + "".join(f"{r[n][0]:26.1f}{r[n][1]:12.1f}" for n in SZ))
for a, b in (("sft_s0", "base"), ("sft_all", "base"), ("ukb_only", "base"), ("mimic_only", "base")):
    if a in SC and b in SC:
        t = {n: boot([x for x, w in zip(QS[n], SZ[n]) if w == 0], (fc(a, QS[n]) - fc(b, QS[n]))[SZ[n] == 0]) for n in SZ}; J[f"B|sizewrong|{a}-{b}"] = t
        t3 = {n: boot([x for x, w in zip(QS[n], SZ[n]) if w == 0], np.array([float(PR[a][x["id"]] == x["gold"]) - float(PR[b][x["id"]] == x["gold"]) for x in QS[n]])[SZ[n] == 0]) for n in SZ}; J[f"B|sizewrong3|{a}-{b}"] = t3
        L(f"    where the size reference is wrong, {NAME[a]}  minus  {NAME[b]}:  " + " | ".join(f"{n} {fmt(t[n])}  (three-option answer {fmt(t3[n])})" for n in SZ))
_f = np.array([x["meta"]["family"] for x in QS["UKB cross"]]); _r = SZ["UKB cross"]; _v0 = fc("base", QS["UKB cross"]); _v1 = fc("sft_s0", QS["UKB cross"]); J["B|size_fam"] = {}
for f in FAMS:
    s = _f == f
    if (s & (_r == 0)).sum() >= 20: J["B|size_fam"][f] = [int(s.sum()), 100 * float(np.nanmean(_r[s])), int((s & (_r == 0)).sum()), 100 * float(_v0[s & (_r == 0)].mean()), 100 * float(_v1[s & (_r == 0)].mean())]; L(f"    UKB {f}: {int(s.sum())} q, size reference {J['B|size_fam'][f][1]:.1f}; where it is wrong ({J['B|size_fam'][f][2]} q): untrained {J['B|size_fam'][f][3]:.1f} -> SFT 9.6k {J['B|size_fam'][f][4]:.1f}")
# ---------- C
UD = QS["UKB within"] + QS["UKB cross"]; L("\nC. FORCED CHOICE BY QUESTION FAMILY (UK Biobank, within + cross, true answer a direction)")
L(f"  {'':38s}" + "".join(f"{f:>8s}" for f in FAMS)); L(f"  {'questions':38s}" + "".join(f"{sum(x['meta']['family'] == f for x in UD):8d}" for f in FAMS))
for a in FULL: L(f"  {NAME[a]:38s}" + "".join(f"{100 * np.nanmean(fc(a, [x for x in UD if x['meta']['family'] == f])):8.1f}" for f in FAMS))
# ---------- D
core = [x for x in S if x["core"]]; CU = [x for x in core if x["set"].startswith("ukb_test") and x["gold"] != 2]; CM = [x for x in core if x["set"].startswith("mimic_test") and x["gold"] != 2]; fam = lambda Q, *f: [x for x in Q if x["meta"]["family"] in f]
COLS = [("C2D", fam(CU, "C2D")), ("C2B", fam(CU, "C2B")), ("B2C", fam(CU, "B2C")), ("drug", fam(CU, "R2B")), ("genetics", fam(CU, "G2B", "G2C", "G2D")), ("UKB all", CU), ("UKB W", [x for x in CU if x["set"].endswith("within")]), ("UKB X", [x for x in CU if x["set"].endswith("cross")]), ("MIMIC", CM)]
def reps(a): return [b for b in [a] + [f"{a}_r{i}" for i in (1, 2)] + [f"{a}_s{i}" for i in (1, 2)] if b in SC]
def rowof(a): return [float(np.mean([100 * np.nanmean(fc(b, Q)) for b in reps(a)])) for _, Q in COLS]
L("\nD. QUESTION DIVERSITY IN FORCED CHOICE (every model: UK Biobank training questions only, 300 steps; chance 50%). 'runs' = question draws / training seeds averaged; the range over runs is given for 'UKB all'.")
L(f"  {'':18s}{'n':>6s}{'runs':>5s}" + "".join(f"{n:>9s}" for n, _ in COLS) + "   range of 'UKB all' over runs")
GR = [("untrained", ["base"]), ("one family", ["div_K1_C2D", "div_K1_C2B", "div_K1_B2C"]), ("one family, every question of it", ["div_K1_C2D_big", "div_K1_B2C_big"]), ("two families", ["div_K2_C2D_C2B", "div_K2_C2D_B2C", "div_K2_C2B_B2C"]), ("three disease families", ["div_K3_dis"]),
      ("seven families, by number of questions", ["div_N450", "div_N900", "div_K7_all", "div_N3600"]), ("number of entities (1,092 questions)", ["div_E15", "div_E40s", "div_E93s"]), ("question forms", ["div_F_W", "div_F_X", "div_F_WX", "div_F_WXS", "div_F_WXE", "div_F_E"]),
      ("which questions to ask (600 + 1,200)", ["act_easy", "act_rand", "act_unc"]), ("reference: the full SFT sets (2 epochs)", ["sft_s0", "sft_all"])]
_rc = np.array([rule(x) if x["set"].endswith("within") else 0.5 for x in CU])
_idx = {x["id"]: k for k, x in enumerate(CU)}; J["D|rule"] = {n: 100 * float(np.mean([_rc[_idx[x["id"]]] for x in Q_])) for n, Q_ in COLS if n != "MIMIC"}
L(f"  {'target rule, no model (two-entity = 50)':29s}" + "".join((f"{J['D|rule'][n]:9.1f}" if n in J["D|rule"] else f"{'':9s}") for n, _ in COLS))
for g, arms in GR:
    arms = [a for a in arms if a in SC]
    if not arms: continue
    L(f"  -- {g}"); rows = {}
    for a in arms:
        r = rowof(a); rows[a] = r; rr = [100 * np.nanmean(fc(b, CU)) for b in reps(a)]; n = man.get(a[4:], {}).get("n", 1800 if a.startswith("act") else 0); J[f"D|{a}"] = dict(zip([n_ for n_, _ in COLS], r), runs=len(rr), all_runs=rr)
        L(f"  {a:18s}{n:6d}{len(rr):5d}" + "".join(f"{v:9.1f}" for v in r) + (f"   {min(rr):.1f} - {max(rr):.1f}" if len(rr) > 1 else ""))
    if len(arms) > 1 and g in ("one family", "two families"): L(f"  {'   mean':18s}{'':11s}" + "".join(f"{np.mean([rows[a][k] for a in arms]):9.1f}" for k in range(len(COLS))))
# ---------- E
def auc(conf, ok):
    o = np.argsort(conf); r = np.empty(len(conf)); r[o] = np.arange(1, len(conf) + 1); n1 = ok.sum(); n0 = len(ok) - n1; return float((r[ok == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
L("\nE. CONFIDENCE (three options, original order). conf = probability of the chosen letter. AUC = how well confidence separates right from wrong answers (0.5 none, 1 perfect); 'top half' = accuracy on the more confident half of the questions.")
L(f"  {'':38s}{'UKB test: acc':>14s}{'AUC':>7s}{'top half':>10s}{'calib. gap':>11s}   {'MIMIC test: acc':>15s}{'AUC':>7s}{'top half':>10s}")
for a in FULL:
    cells = []
    for Q in (U, [x for x in S if x["set"].startswith("mimic_test")]):
        s = np.array([SC[a][x["id"]][:3] for x in Q]); p = np.exp(s - s.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); pr = p.argmax(1); conf = p.max(1); ok = (pr == np.array([x["gold"] for x in Q])).astype(float); top = conf >= np.median(conf)
        cells.append((100 * ok.mean(), auc(conf, ok), 100 * ok[top].mean(), 100 * (conf.mean() - ok.mean())))
    J[f"E|{a}"] = cells; L(f"  {NAME[a]:38s}{cells[0][0]:14.1f}{cells[0][1]:7.3f}{cells[0][2]:10.1f}{cells[0][3]:+11.1f}   {cells[1][0]:15.1f}{cells[1][1]:7.3f}{cells[1][2]:10.1f}")
open(HERE + "direction.txt", "w").write("\n".join(lines) + "\n"); json.dump(J, open(HERE + "out/direction.json", "w"), indent=1)
