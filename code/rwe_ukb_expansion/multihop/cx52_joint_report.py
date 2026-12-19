#!/usr/bin/env python3
"""Report of the joint experiment (out/xj_prereg.json; arms of cx51_train_joint.py). Written 2026-12-18 before any run, frozen with the registration.
Scores on the held-out entities of the paired group questions (660 flip pairs of suite_cx.json, 660 stable pairs of suite_cx_stable.json, forms pick3 / cmp / size / evid):
  flip, stable   pair accuracy, a pair counts when both of its questions are right
  bal            mean of flip and stable
  nat            flip and stable weighted by the cohort's own mix of decided pairs on these entities (W = 660 / (660 + 24,083) flip pairs)
  chgflip, chgstable   share of pairs answered differently in the two groups
Intervals: 2,000 draws over entity clusters, the seeds of an arm averaged inside every draw. p = two-sided bootstrap p of a difference.
PRIMARY 1  JT - JP on bal        PRIMARY 2  JT - Sonnet on nat        (Holm over the two, supported with adjusted p < 0.05 and a positive value)
Retention: three-option accuracy on the confirmatory test of the pool (downstream/suite_gconf.json), mean over the 23 scored types, intervals over its entity clusters.
Usage: python cx52_joint_report.py            (refuses unless every registered run has its answer files)
       python cx52_joint_report.py --interim  (prints what exists, writes out/xj_interim.md only, for checking that runs are healthy)"""
import collections, json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; B = os.path.dirname(H.rstrip("/")) + "/"; R = B + "drugbench/out/"; D = B + "downstream/"; INTERIM = "--interim" in sys.argv
PAIRF = ("pick3", "cmp", "size", "evid"); NDRAW = 2000
ARMS = collections.OrderedDict([("Sonnet 5.5, closed-book", ["sonnet"]), ("Haiku 5.5, closed-book", ["haiku"]), ("Qwen2.5-7B untrained", ["base7"]), ("group rule, no entity", ["rule2"]),
    ("pool only (V14439)", [f"refv{s}" for s in (20, 21, 22, 23, 24)]), ("pool only, answers permuted (P14439)", [f"refp{s}" for s in (20, 21, 22)]),
    ("group questions only (M1T)", [f"m1t{s}" for s in (50, 51, 52)]), ("group questions only, permuted (M1P)", [f"m1p{s}" for s in (50, 51, 52)]),
    ("JT joint", [f"jt{s}" for s in (50, 51, 52)]), ("JP joint, group answers permuted", [f"jp{s}" for s in (50, 51, 52)]),
    ("ST pool then group questions", [f"st{s}" for s in (50, 51, 52)]), ("SP pool then permuted group answers", [f"sp{s}" for s in (50, 51, 52)])])
K = dict(sonnet="Sonnet 5.5, closed-book", haiku="Haiku 5.5, closed-book", base="Qwen2.5-7B untrained", rule="group rule, no entity", pool="pool only (V14439)", poolp="pool only, answers permuted (P14439)",
         m1t="group questions only (M1T)", m1p="group questions only, permuted (M1P)", jt="JT joint", jp="JP joint, group answers permuted", st="ST pool then group questions", sp="SP pool then permuted group answers")
have = lambda r: os.path.exists(R + f"cx_{r}.json") and os.path.exists(R + f"cs_{r}.json")
S = {k: [x for x in json.load(open(H + f)) if x.get("mode") == "letter" and x["meta"]["form"] in PAIRF] for k, f in (("flip", "suite_cx.json"), ("stable", "suite_cx_stable.json"))}
def pairs(L):
    d = collections.defaultdict(dict)
    for x in L: d[x["meta"]["pair"]][x["meta"]["group"]] = x
    assert all(len(v) == 2 for v in d.values()); return {p: [v[g] for g in sorted(v)] for p, v in d.items()}
PR = {k: pairs(S[k]) for k in S}; assert len(PR["flip"]) == len(PR["stable"]) == 660
CL = sorted({v[0]["meta"]["cluster"] for k in PR for v in PR[k].values()}); IX = {c: i for i, c in enumerate(CL)}; NC = len(CL)
info = json.load(open(H + "out/cs_info.json"))["pairs"]; NF = sum(info[f"held|{f}"]["flip_pairs"] for f in PAIRF); NS = sum(info[f"held|{f}"]["stable_candidates"] for f in PAIRF); W = NF / (NF + NS); assert NF == 660
def whole(r):
    if not have(r): return False
    for k, pre in (("flip", "cx"), ("stable", "cs")):
        res = json.load(open(R + f"{pre}_{r}.json"))["res"]
        if any(x["id"] not in res for x in S[k]): return False
    return True
missing = [r for a in ARMS for r in ARMS[a] if not whole(r)]
if missing and not INTERIM: sys.exit("cx52_joint_report.py: registered runs without complete answers: " + ", ".join(missing) + ". Nothing written.")
for a in list(ARMS):
    ARMS[a] = [r for r in ARMS[a] if whole(r)]
    if not ARMS[a]: del ARMS[a]
def unit(run):
    out = []
    for k, pre in (("flip", "cx"), ("stable", "cs")):
        res = json.load(open(R + f"{pre}_{run}.json"))["res"]
        for p, v in PR[k].items():
            a, b = res[v[0]["id"]]["pred"], res[v[1]["id"]]["pred"]
            out.append((IX[v[0]["meta"]["cluster"]], k, v[0]["meta"]["form"], float(a == v[0]["gold"] and b == v[1]["gold"]), float(a != b), p, v[0]["meta"]["start"]))
    return out
U = {r: unit(r) for a in ARMS for r in ARMS[a]}; rng = np.random.default_rng(0); CNT = rng.multinomial(NC, np.ones(NC) / NC, size=NDRAW).astype(float)
ruleok = {u[5]: u[3] for u in U["rule2"] if u[1] == "flip"}
def frac(run, kind, col, keep=None):
    """point value and draws of a mean over pairs of one kind"""
    n = np.zeros(NC); s = np.zeros(NC)
    for u in U[run]:
        if u[1] == kind and (keep is None or keep(u)): n[u[0]] += 1; s[u[0]] += u[col]
    return 100 * s.sum() / max(1.0, n.sum()), 100 * (CNT @ s) / np.maximum(1e-9, CNT @ n)
def meas(arm, m, keep=None):
    def one(run):
        if m in ("flip", "stable"): return frac(run, m, 3, keep)
        if m == "chgflip": return frac(run, "flip", 4, keep)
        if m == "chgstable": return frac(run, "stable", 4, keep)
        f, s = frac(run, "flip", 3, keep), frac(run, "stable", 3, keep); w = 0.5 if m == "bal" else W
        return w * f[0] + (1 - w) * s[0], w * f[1] + (1 - w) * s[1]
    v = [one(r) for r in ARMS[arm]]; return float(np.mean([x[0] for x in v])), np.mean([x[1] for x in v], axis=0)
def ci(p, d): return [round(p, 1), round(float(np.percentile(d, 2.5)), 1), round(float(np.percentile(d, 97.5)), 1)]
def diff(a, b, m, keep=None):
    if K[a] not in ARMS or K[b] not in ARMS: return None
    x, y = meas(K[a], m, keep), meas(K[b], m, keep); d = x[1] - y[1]; p = 2 * min(float(np.mean(d <= 0)), float(np.mean(d >= 0)))
    return dict(est=ci(x[0] - y[0], d), p=round(min(1.0, max(p, 1.0 / NDRAW)), 4))
def breakeven(a, b):
    """share of flip pairs above which arm a is ahead of arm b (None when a is ahead at every share or at none)"""
    fa, sa, fb, sb = meas(K[a], "flip"), meas(K[a], "stable"), meas(K[b], "flip"), meas(K[b], "stable")
    def w(fa, sa, fb, sb):
        den = (fa - sa) - (fb - sb); x = np.where(np.abs(den) > 1e-9, (sb - sa) / np.where(np.abs(den) > 1e-9, den, 1.0), np.nan); return 100 * x
    p = float(w(fa[0], sa[0], fb[0], sb[0])); d = w(fa[1], sa[1], fb[1], sb[1]); d = np.clip(d[np.isfinite(d)], 0, 100)
    return dict(point=round(p, 1), lo=round(float(np.percentile(d, 2.5)), 1), hi=round(float(np.percentile(d, 97.5)), 1), ahead_at_cohort_mix_in_draws=round(100 * float(np.mean(meas(K[a], "nat")[1] > meas(K[b], "nat")[1])), 1))
OUT = dict(interim=INTERIM, missing=missing, weight_flip_pct=round(100 * W, 2), clusters=NC, draws=NDRAW, arms={}, by_seed={}, by_form={}, diff={}, primary={}, sensitivity={}, retention={})
for a in ARMS:
    OUT["arms"][a] = dict(runs=ARMS[a], **{m: ci(*meas(a, m)) for m in ("flip", "stable", "bal", "nat", "chgflip", "chgstable")})
    OUT["arms"][a]["flip_rule_wrong"] = ci(*meas(a, "flip", keep=lambda u: ruleok.get(u[5], 1) == 0)); OUT["arms"][a]["flip_rule_right"] = ci(*meas(a, "flip", keep=lambda u: ruleok.get(u[5], 0) == 1))
    OUT["by_seed"][a] = {r: [round(frac(r, "flip", 3)[0], 1), round(frac(r, "stable", 3)[0], 1)] for r in ARMS[a]}
    OUT["by_form"][a] = {f: [round(meas(a, "flip", keep=lambda u, f=f: u[2] == f)[0], 1), round(meas(a, "stable", keep=lambda u, f=f: u[2] == f)[0], 1)] for f in PAIRF}
PRIM = (("P1 JT - JP, bal", "jt", "jp", "bal"), ("P2 JT - Sonnet, nat", "jt", "sonnet", "nat"))
SEC = [("jt", "sonnet", m) for m in ("bal", "flip", "stable")] + [("jt", "haiku", "nat"), ("jt", "haiku", "bal")] + [("jt", "m1t", m) for m in ("flip", "stable", "bal", "nat")] + [("jt", "pool", m) for m in ("flip", "stable", "bal", "nat")] + \
      [("jt", "rule", m) for m in ("flip", "stable", "bal")] + [("jt", "jp", m) for m in ("flip", "stable", "nat")] + [("st", "sp", "bal"), ("st", "sonnet", "nat"), ("st", "sonnet", "bal")] + [("st", "jt", m) for m in ("flip", "stable", "bal", "nat")] + \
      [("pool", "poolp", "stable"), ("pool", "sonnet", "nat"), ("m1t", "sonnet", "nat"), ("st", "m1t", "flip"), ("st", "pool", "stable")]
pv = []
for name, a, b, m in PRIM:
    d = diff(a, b, m); OUT["primary"][name] = d; pv.append((d["p"] if d else 1.0, name))
for rank, (p, name) in enumerate(sorted(pv)):
    if OUT["primary"][name]: OUT["primary"][name]["p_holm"] = round(min(1.0, max([(len(pv) - i) * q for i, (q, _) in enumerate(sorted(pv)[:rank + 1])])), 4); OUT["primary"][name]["supported"] = bool(OUT["primary"][name]["p_holm"] < 0.05 and OUT["primary"][name]["est"][0] > 0)
for a, b, m in SEC: OUT["diff"][f"{a} - {b}, {m}"] = diff(a, b, m)
wrong = lambda u: ruleok.get(u[5], 1) == 0
for a, b in (("jt", "rule"), ("jt", "m1t"), ("jt", "jp"), ("st", "m1t")): OUT["diff"][f"{a} - {b}, flip pairs the rule gets wrong"] = diff(a, b, "flip", keep=wrong)
for a, b in (("jt", "sonnet"), ("st", "sonnet"), ("m1t", "sonnet")):
    if K[a] in ARMS: OUT["diff"][f"break-even share of flip pairs, {a} against {b}"] = breakeven(a, b)
noob = lambda u: u[6] != "obesity"                                                          # obesity is named as a group in 49 pool questions, never as their entity
OUT["sensitivity"]["pairs about the entity obesity"] = dict(flip=sum(u[1] == "flip" and u[6] == "obesity" for u in U["sonnet"]), stable=sum(u[1] == "stable" and u[6] == "obesity" for u in U["sonnet"]))
for name, a, b, m in PRIM + (("JT - pool only, flip", "jt", "pool", "flip"),): OUT["sensitivity"][name + ", without obesity"] = diff(a, b, m, keep=noob)
# retention on the questions that name no group
GS = json.load(open(D + "suite_gconf.json")); GT = json.load(open(D + "out/g_conf_types.json"))["scored_types"]; gby = {x["id"]: x for x in GS}; GC = sorted({x["meta"]["cluster"] for x in GS}); gix = {c: i for i, c in enumerate(GC)}
gcnt = np.random.default_rng(1).multinomial(len(GC), np.ones(len(GC)) / len(GC), size=NDRAW).astype(float)
def conf(f):
    J = json.load(open(f)); n = np.zeros((len(GT), len(GC))); s = np.zeros((len(GT), len(GC))); assert len(J["ids"]) == len(GS)
    for i, p in zip(J["ids"], J["pred"]):
        x = gby[i]
        if x["meta"]["type"] in GT: t = GT.index(x["meta"]["type"]); n[t, gix[x["meta"]["cluster"]]] += 1; s[t, gix[x["meta"]["cluster"]]] += float(p == x["gold"])
    return 100 * float(np.mean(s.sum(1) / n.sum(1))), 100 * np.mean((gcnt @ s.T) / np.maximum(1e-9, gcnt @ n.T), axis=1)
CF = collections.OrderedDict([("untrained", ["gr_BASE_test"]), ("pool only (V14439)", [f"gv_V14439_s{s}_conf" for s in (20, 21, 22, 23, 24)]), ("pool only, permuted (P14439)", [f"gv_P14439_s{s}_conf" for s in (20, 21, 22)]),
                              ("JT joint", [f"xj_JT_s{s}_conf" for s in (50, 51, 52)]), ("JP joint, group answers permuted", [f"xj_JP_s{s}_conf" for s in (50, 51, 52)]), ("ST pool then group questions", [f"xj_ST_s{s}_conf" for s in (50, 51, 52)]), ("SP pool then permuted group answers", [f"xj_SP_s{s}_conf" for s in (50, 51, 52)])])
cv = {}
for a, runs in CF.items():
    v = [conf(D + f"out/{r}.json") for r in runs if os.path.exists(D + f"out/{r}.json")]
    if not v: continue
    if len(v) < len(runs) and not INTERIM: sys.exit("cx52_joint_report.py: confirmatory answers missing for " + a)
    cv[a] = (float(np.mean([x[0] for x in v])), np.mean([x[1] for x in v], axis=0)); OUT["retention"][a] = dict(macro=ci(*cv[a]), by_seed=[round(x[0], 1) for x in v])
for a in ("JT joint", "ST pool then group questions", "JP joint, group answers permuted"):
    if a in cv and "pool only (V14439)" in cv: d = cv[a][1] - cv["pool only (V14439)"][1]; OUT["retention"][a + " - pool only"] = ci(cv[a][0] - cv["pool only (V14439)"][0], d)
L = ["# Joint training on the broad pool and the paired group questions" + (" (INTERIM, runs missing: " + ", ".join(missing) + ")" if missing else ""), "",
     f"Held-out entities, 660 flip pairs and 660 stable pairs, {NC} entity clusters, {NDRAW} draws. Cohort mix: {100 * W:.2f}% flip pairs.", "",
     "| arm | runs | flip | stable | balanced | cohort mix | flip, rule wrong | flip, rule right | changed flip | changed stable |", "|---|---|---|---|---|---|---|---|---|---|"]
f3 = lambda v: f"{v[0]} [{v[1]}, {v[2]}]"
for a, o in OUT["arms"].items(): L.append(f"| {a} | {len(o['runs'])} | {o['flip'][0]} | {o['stable'][0]} | {f3(o['bal'])} | {f3(o['nat'])} | {o['flip_rule_wrong'][0]} | {o['flip_rule_right'][0]} | {o['chgflip'][0]} | {o['chgstable'][0]} |")
L += ["", "## Primary comparisons (Holm over the two)", ""] + [f"- {k}: {f3(v['est'])}, p {v['p']}, Holm p {v.get('p_holm')}, supported {v.get('supported')}" for k, v in OUT["primary"].items() if v]
L += ["", "## Secondary", ""] + [f"- {k}: " + (f"{f3(v['est'])}, p {v['p']}" if "est" in v else json.dumps(v)) for k, v in OUT["diff"].items() if v]
L += ["", "## Sensitivity", ""] + [f"- {k}: " + (f"{f3(v['est'])}, p {v['p']}" if isinstance(v, dict) and "est" in v else json.dumps(v)) for k, v in OUT["sensitivity"].items() if v]
L += ["", "## Questions that name no group (confirmatory test of the pool, three-option accuracy, mean over 23 types)", ""] + [f"- {k}: " + (f"{f3(v['macro'])}, by seed {v['by_seed']}" if isinstance(v, dict) else f3(v)) for k, v in OUT["retention"].items()]
L += ["", "## By seed (flip, stable)", ""] + [f"- {a}: {v}" for a, v in OUT["by_seed"].items()] + ["", "## By form (flip, stable)", ""] + [f"- {a}: {v}" for a, v in OUT["by_form"].items()]
name = "xj_interim" if INTERIM else "xj_report"
if not INTERIM: json.dump(OUT, open(H + f"out/{name}.json", "w"), indent=1)
open(H + f"out/{name}.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
