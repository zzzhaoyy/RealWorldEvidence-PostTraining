#!/usr/bin/env python3
"""Paired context questions (the same question inside the two groups of one grouping variable), 2026-12-18; nothing is typed by hand.
Bank: rwe_ukb_expansion_20261130/multihop (cx10_build.py flip pairs, cx13_stable_build.py stable pairs, validation and test entities only).
Runs: mixed post-training of cx41_train_mixed.py, pre-registered in multihop/out/xe_prereg.json (arms M1T true answers and M1P answers permuted within task,
seeds 50 to 52), the untrained model, the entity-blind group rule of cx22_rule_ref.py (rule2), closed-book Sonnet and Haiku, and the earlier single runs on
flip pairs only (ct50 true, cp50 permuted), which were not pre-registered and are reported as such.
Scores are those of cx21_summary.py (pair accuracy = both questions of a pair right; balanced = mean of flip and stable pair accuracy; entity clusters resampled
jointly over both banks, 2,000 draws). A seed mean is the mean of the per-seed scores inside every draw, so intervals are conditional on the fitted models.
The paper macros are written only when every seed of the pre-registered single-attribute arms has both result files (rule: nothing is reported from an unfinished grid).
Usage: python3 scripts/pt2_context.py            -> generated/numbers_context.tex (macros \\ncx*), generated/tab_context.tex
       python3 scripts/pt2_context.py --partial  -> prints what exists, writes nothing"""
import collections, json, os, sys
import numpy as np
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/acl2027_rwe_posttrain_v2/"; H = "/path/to/workspace/rwe_ukb_expansion_20261130/multihop/"
R = "/path/to/workspace/rwe_ukb_expansion_20261130/drugbench/out/"; PARTIAL = "--partial" in sys.argv
PAIRF = ("pick3", "cmp", "size", "evid"); SEEDS = (50, 51, 52)
PRE = json.load(open(H + "out/xe_prereg.json")); assert PRE["seeds"] == list(SEEDS) and PRE["arms"][:2] == ["M1T", "M1P"]
ARMS = collections.OrderedDict([("sonnet", ["sonnet"]), ("haiku", ["haiku"]), ("sonnetold", ["sonnet46"]), ("haikuold", ["haiku45"]), ("base", ["base7"]), ("rule", ["rule2"]), ("perm", [f"m1p{s}" for s in SEEDS]), ("true", [f"m1t{s}" for s in SEEDS]),
                                ("flipperm", ["cp50"]), ("fliptrue", ["ct50"])])
have = lambda r: os.path.exists(R + f"cx_{r}.json") and os.path.exists(R + f"cs_{r}.json")
missing = [r for a in ("true", "perm") for r in ARMS[a] if not have(r)]
def whole(r):
    """an optional frontier run enters only when it holds an answer record for every lettered question of both banks (a run cut short by a usage limit stays out)"""
    if not have(r): return False
    for pre, f in (("cx", "suite_cx.json"), ("cs", "suite_cx_stable.json")):
        res = json.load(open(R + f"{pre}_{r}.json"))["res"]
        if any(x["id"] not in res for x in json.load(open(H + f)) if x.get("mode") == "letter" and x["meta"]["form"] in ("pick3", "cmp", "size", "evid")): return False
    return True
LEFT_OUT = [a for a in ("sonnetold", "haikuold") if not whole(ARMS[a][0])]
for a in LEFT_OUT: del ARMS[a]
if LEFT_OUT: print("pt2_context.py: optional frontier rows left out (run missing or incomplete):", ", ".join(LEFT_OUT))
XJ = collections.OrderedDict([("pool", [f"refv{s}" for s in (20, 21, 22, 23, 24)]), ("poolperm", [f"refp{s}" for s in (20, 21, 22)]), ("joint", [f"jt{s}" for s in SEEDS]), ("jointperm", [f"jp{s}" for s in SEEDS]),
                              ("seq", [f"st{s}" for s in SEEDS]), ("seqperm", [f"sp{s}" for s in SEEDS])])
XR = H + "out/xj_report.json"     # joint experiment (multihop/out/xj_prereg.json): cx52_joint_report.py writes this file only when all 12 runs and 8 reference evaluations are complete
XJOK = os.path.exists(XR) and all(whole(r) for a in XJ for r in XJ[a])
if XJOK: ARMS.update(XJ)
else: print("pt2_context.py: joint experiment not complete, its rows and macros are left out")
if missing and not PARTIAL: sys.exit("pt2_context.py: the pre-registered grid is not complete, missing " + ", ".join(missing) + ". Nothing written.")
if PARTIAL:
    for a in ("true", "perm"): ARMS[a] = [r for r in ARMS[a] if have(r)]
S = {k: [x for x in json.load(open(H + f)) if x.get("mode") == "letter" and x["meta"]["form"] in PAIRF] for k, f in (("flip", "suite_cx.json"), ("stable", "suite_cx_stable.json"))}
TR = {k: [x for x in json.load(open(H + f)) if x.get("mode") == "letter"] for k, f in (("flip", "suite_cx_train.json"), ("stable", "suite_cx_stable_train.json"))}
def pairs(L):
    D = collections.defaultdict(dict)
    for x in L: D[x["meta"]["pair"]][x["meta"]["group"]] = x
    assert all(len(v) == 2 for v in D.values()); return D
PR = {k: pairs(S[k]) for k in S}
assert all(v[0]["gold"] != v[1]["gold"] or v[0]["meta"]["gold_name"] != v[1]["meta"]["gold_name"] for v in PR["flip"].values()), "flip pairs have two different verified answers"
assert all(v[0]["meta"]["gold_name"] == v[1]["meta"]["gold_name"] for v in PR["stable"].values()), "stable pairs have one verified answer"
assert all(x["meta"]["split"] in ("val", "test") for k in S for x in S[k]) and all(x["meta"]["split"] == "train" for k in TR for x in TR[k])
CL = sorted({v[0]["meta"]["cluster"] for k in PR for v in PR[k].values()}); IX = {c: i for i, c in enumerate(CL)}; rng = np.random.default_rng(0); DRAW = rng.integers(0, len(CL), (2000, len(CL)))
def unit(run):
    """per pair: cluster index, bank, form, both right, answered the same"""
    out = []
    for k, pre in (("flip", "cx"), ("stable", "cs")):
        res = json.load(open(R + f"{pre}_{run}.json"))["res"]
        for p, v in PR[k].items():
            assert v[0]["id"] in res and v[1]["id"] in res, (run, k, p)
            a, b = res[v[0]["id"]]["pred"], res[v[1]["id"]]["pred"]
            out.append((IX[v[0]["meta"]["cluster"]], k, v[0]["meta"]["form"], float(a == v[0]["gold"] and b == v[1]["gold"]), float(a == b), p))
    return out
U = {r: unit(r) for a in ARMS for r in ARMS[a] if have(r)}
def sums(run, bank, key, form=None, keep=None):
    s = np.zeros(len(CL)); n = np.zeros(len(CL))
    for c, k, f, both, same, p in U[run]:
        if k == bank and (form is None or f == form) and (keep is None or p in keep): s[c] += both if key == "pair" else 1 - same; n[c] += 1
    return s, n
def ratio(sn, d=None):
    s, n = sn
    return s.sum() / n.sum() if d is None else s[d].sum(1) / np.maximum(n[d].sum(1), 1)
MEAS = {"flip": lambda r, d, **kw: ratio(sums(r, "flip", "pair", **kw), d), "stable": lambda r, d, **kw: ratio(sums(r, "stable", "pair", **kw), d),
        "bal": lambda r, d, **kw: (ratio(sums(r, "flip", "pair", **kw), d) + ratio(sums(r, "stable", "pair", **kw), d)) / 2,
        "chgflip": lambda r, d, **kw: ratio(sums(r, "flip", "chg", **kw), d), "chgstable": lambda r, d, **kw: ratio(sums(r, "stable", "chg", **kw), d),
        "when": lambda r, d, **kw: 0.5 + (ratio(sums(r, "flip", "chg", **kw), d) - ratio(sums(r, "stable", "chg", **kw), d)) / 2}
CSI = json.load(open(H + "out/cs_info.json"))["pairs"]; NF = {f: CSI[f"held|{f}"]["flip_pairs"] for f in PAIRF}; NS = {f: CSI[f"held|{f}"]["stable_candidates"] for f in PAIRF}
assert all(NF[f] == sum(v[0]["meta"]["form"] == f for v in PR["flip"].values()) for f in PAIRF), "every flip pair of the held-out entities is in the bank"
WF = {f: NF[f] / (NF[f] + NS[f]) for f in PAIRF}; W = sum(NF.values()) / (sum(NF.values()) + sum(NS.values()))      # share of flip pairs among pairs with two decided answers
MEAS["nat"] = lambda r, d, **kw: W * ratio(sums(r, "flip", "pair", **kw), d) + (1 - W) * ratio(sums(r, "stable", "pair", **kw), d)
def val(arm, m, d=None, **kw): return np.mean([MEAS[m](r, d, **kw) for r in ARMS[arm]], axis=0)
def est(arm, m, **kw): b = val(arm, m, DRAW, **kw); return [100 * float(val(arm, m, **kw)), 100 * float(np.percentile(b, 2.5)), 100 * float(np.percentile(b, 97.5))]
def dif(a, b, m, **kw): d = val(a, m, DRAW, **kw) - val(b, m, DRAW, **kw); return [100 * float(val(a, m, **kw) - val(b, m, **kw)), 100 * float(np.percentile(d, 2.5)), 100 * float(np.percentile(d, 97.5))]
def breakeven(a, b):
    """share of flip pairs (%) above which arm a is ahead of arm b on the mixture w * flip + (1 - w) * stable; a is ahead on flip pairs and behind on stable pairs"""
    def w(d=None):
        up = val(b, "stable", d) - val(a, "stable", d); dn = (val(a, "flip", d) - val(b, "flip", d)) + up; return np.clip(up / np.where(np.abs(dn) < 1e-9, 1e-9, dn), 0, 1)
    bs = w(DRAW); return [100 * float(w()), 100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))]
# ---- the single-run numbers must be those of the frozen cx21_summary.py (first seed, written when the training ran)
chk = H + "out/cx_summary_mixed.json"
if os.path.exists(chk):
    C = json.load(open(chk))["runs"]
    for run, arm in (("sonnet", "sonnet"), ("rule2", "rule"), ("base7", "base")):
        for m, c in (("flip", "flip pair"), ("stable", "stable pair"), ("bal", "balanced")): assert abs(est(arm, m)[0] - C[run][c][0]) < 0.06, (run, m, est(arm, m)[0], C[run][c][0])
    for run in ("m1t50", "m1p50"):
        for m, c in (("flip", "flip pair"), ("stable", "stable pair"), ("bal", "balanced")):
            v = 100 * float(MEAS[m](run, None)); assert abs(v - C[run][c][0]) < 0.06, (run, m, v, C[run][c][0])
CP = H + "out/cx_paper.json"; print("cx_paper.json", "present" if os.path.exists(CP) else "absent")
if PARTIAL:
    print("seeds present:", {a: ARMS[a] for a in ("true", "perm")})
    for a in ARMS: print(f"{a:9s}", " ".join(f"{m} {est(a, m)[0]:5.1f} [{est(a, m)[1]:.1f}, {est(a, m)[2]:.1f}]" for m in ("flip", "stable", "bal", "when", "nat")))
    print("stable share of decided pairs by form:", {f: round(100 * (1 - WF[f]), 1) for f in PAIRF}, "all", round(100 * (1 - W), 2))
    for a, b in (("true", "perm"), ("true", "rule"), ("true", "sonnet"), ("true", "haiku"), ("true", "base")):
        print(f"{a} - {b}:", " ".join(f"{m} {dif(a, b, m)[0]:+.1f} [{dif(a, b, m)[1]:+.1f}, {dif(a, b, m)[2]:+.1f}]" for m in ("flip", "stable", "bal", "when", "nat")))
    print("break-even share of flip pairs against Sonnet:", [round(x, 1) for x in breakeven("true", "sonnet")], "against Haiku:", [round(x, 1) for x in breakeven("true", "haiku")], "| clusters", len(CL))
    print("per seed balanced:", {r: round(100 * float(MEAS["bal"](r, None)), 1) for a in ("true", "perm") for r in ARMS[a]})
    sys.exit(0)
M = {}
def sgn(v, nd=1): s = f"{abs(v):.{nd}f}"; return ("+" if round(v, nd) >= 0 else "$-$") + s
def put(k, v, nd=1, sign=False, intg=False): assert k not in M, k; M[k] = f"{int(round(v)):,}" if intg else sgn(v, nd) if sign else f"{v:.{nd}f}"
def put3(k, e): put(k, e[0], sign=True); put(k + "Lo", e[1], sign=True); put(k + "Hi", e[2], sign=True)
NM = dict(sonnetold="SonnetOld", haikuold="HaikuOld", sonnet="Sonnet", haiku="Haiku", base="Base", rule="Rule", perm="Perm", true="True", flipperm="FlipPerm", fliptrue="FlipTrue",
          pool="Pool", poolperm="PoolPerm", joint="Joint", jointperm="JointPerm", seq="Seq", seqperm="SeqPerm")
for a in ARMS:
    for m, t in (("flip", "Flip"), ("stable", "Stable"), ("bal", "Bal"), ("chgflip", "ChgFlip"), ("chgstable", "ChgStable"), ("when", "When"), ("nat", "Nat")): put(NM[a] + t, est(a, m)[0])
for b in [x for x in ("perm", "rule", "sonnet", "haiku", "sonnetold", "haikuold", "base") if x in ARMS]:
    for m, t in (("bal", "Bal"), ("flip", "Flip"), ("stable", "Stable"), ("when", "When"), ("nat", "Nat")): put3("TrueVs" + NM[b] + t, dif("true", b, m))
seedbal = {r: 100 * float(MEAS["bal"](r, None)) for a in ("true", "perm") for r in ARMS[a]}
put("TrueBalSeedMin", min(seedbal[r] for r in ARMS["true"])); put("TrueBalSeedMax", max(seedbal[r] for r in ARMS["true"])); put("PermBalSeedMax", max(seedbal[r] for r in ARMS["perm"]))
# flip pairs split by whether the entity-blind rule has both questions right (pre-registered secondary analysis)
okp = {p for c, k, f, both, same, p in U["rule2"] if k == "flip" and both == 1}; nop = set(PR["flip"]) - okp
put("RuleRightN", len(okp), intg=True); put("RuleWrongN", len(nop), intg=True)
put("TrueFlipRuleRight", est("true", "flip", keep=okp)[0]); e = est("true", "flip", keep=nop); put("TrueFlipRuleWrong", e[0]); put("TrueFlipRuleWrongLo", e[1]); put("TrueFlipRuleWrongHi", e[2])
put("PermFlipRuleWrong", est("perm", "flip", keep=nop)[0]); put("SonnetFlipRuleWrong", est("sonnet", "flip", keep=nop)[0])
put("NatStablePct", 100 * (1 - W)); put("NatFlipPct", 100 * W, nd=2); put("NatStableMinPct", 100 * (1 - max(WF.values()))); put("NatStableMaxPct", 100 * (1 - min(WF.values())))
# one flip pair for the text (displayed questions carry their clinical meaning): how much more new type 2 diabetes people with ischaemic heart disease have, with and without CKD
EXP = "size|C_ischaemic_heart_disease|C2D|ckd|type2_diabetes"; ev = PR["flip"][EXP]; assert ev[0]["meta"]["split"] == "test"
cell = [c for c in json.load(open(H + "out/cx_cells.json")) if (c["pid"], c["fam"], c["target"], c["mod"]) == ("C_ischaemic_heart_disease", "C2D", "type2_diabetes", "ckd")]; assert len(cell) == 1
def pooled(h): w = [1 / se ** 2 for _, se in h]; return float(np.exp(sum(wi * x for wi, (x, _) in zip(w, h)) / sum(w)))
assert [e["where"] for e in cell[0]["E"]] == ["ckd==1", "ckd==0"]; rr = [pooled(h) for h in cell[0]["h"]]; put("ExRrCkd", rr[0], nd=2); put("ExRrNoCkd", rr[1], nd=2)
assert "between 1.2 and 2" in ev[0]["meta"]["gold_name"] and "above 2" in ev[1]["meta"]["gold_name"] and 1.2 < rr[0] < 2 < rr[1]
def answers(run): res = json.load(open(R + f"cx_{run}.json"))["res"]; return [res[ev[g]["id"]]["pred"] for g in (0, 1)]
gold = [ev[0]["gold"], ev[1]["gold"]]; assert all(answers(r) == gold for r in ARMS["true"]), "example: every seed of the trained model is right in both groups"
assert answers("sonnet") == [gold[0]] * 2 and answers("haiku") == [gold[0]] * 2 and answers("rule2") == [gold[0]] * 2, "example: Sonnet, Haiku and the group rule give the with-CKD answer in both groups"
allright = {p for p in PR["flip"] if all(dict((q, b) for c, k, f, b, sm, q in U[r] if k == "flip")[p] == 1 for r in ARMS["true"])}
put("AllSeedsRightN", len(allright), intg=True); put("AllSeedsRightRuleWrongN", len(allright & nop), intg=True)
be = breakeven("true", "sonnet"); put("BreakSonnet", be[0], nd=0); put("BreakSonnetLo", be[1], nd=0); put("BreakSonnetHi", be[2], nd=0)
assert be[1] > 100 * W, "text: the cohort's share of flip pairs lies below the break-even share against Sonnet"
if os.path.exists(CP) and not os.environ.get("CTX_NOCHECK"):     # CTX_NOCHECK=1 only for a trial build while that file still holds fewer seeds; the curve figure reads this file: one set of numbers in text, table and figure
    J = json.load(open(CP)); KM = dict(true="ours", perm="control", sonnet="sonnet", haiku="haiku", rule="rule2", base="base7", fliptrue="fliponly", sonnetold="sonnet46", haikuold="haiku45")
    assert abs(J["natural_share"] - 100 * W) < 0.01, (J["natural_share"], 100 * W)
    for a, k in KM.items():
        if a in ARMS and k in J["models"]:
            for m, c in (("flip", "flip"), ("stable", "stable"), ("bal", "balanced"), ("nat", "natural")): assert abs(est(a, m)[0] - J["models"][k][c][0]) < 0.06, ("cx_paper.json differs", a, m, est(a, m)[0], J["models"][k][c][0])
# ---- frontier control registered in multihop/out/cx_prereg_frontier2.json: Sonnet is told the group rule in one paragraph (150 flip pairs, 150 stable pairs)
if os.path.exists(R + "cxh_sonnet.json") and os.path.exists(R + "csh_sonnet.json"):
    for k, pre, t in (("flip", "cx", "Flip"), ("stable", "cs", "Stable")):
        hint = json.load(open(R + f"{pre}h_sonnet.json")); plain = json.load(open(R + f"{pre}_sonnet.json"))["res"]; assert hint["model"] == "claude-sonnet-5-5"; hint = hint["res"]
        sub = [v for v in PR[k].values() if v[0]["id"] in hint and v[1]["id"] in hint]; assert len(sub) == 150
        both = lambda res: 100 * np.mean([res[v[0]["id"]]["pred"] == v[0]["gold"] and res[v[1]["id"]]["pred"] == v[1]["gold"] for v in sub]); chg = lambda res: 100 * np.mean([res[v[0]["id"]]["pred"] != res[v[1]["id"]]["pred"] for v in sub])
        put("Hint" + t + "N", len(sub), intg=True); put("NoHint" + t, both(plain)); put("Hint" + t, both(hint)); put("NoHintChg" + t, chg(plain)); put("HintChg" + t, chg(hint))
    assert abs(float(M["HintFlip"]) - float(M["NoHintFlip"])) < 3 and abs(float(M["HintStable"]) - float(M["NoHintStable"])) < 3, "text: the stated rule does not move Sonnet"
# ---- joint experiment: pool and group questions in one model (registered in multihop/out/xj_prereg.json; decision rule there)
if XJOK:
    X = json.load(open(XR)); assert not X["interim"] and not X["missing"]
    KX = dict(joint="JT joint", jointperm="JP joint, group answers permuted", seq="ST pool then group questions", seqperm="SP pool then permuted group answers", pool="pool only (V14439)", poolperm="pool only, answers permuted (P14439)",
              true="group questions only (M1T)", sonnet="Sonnet 5.5, closed-book")
    for a, k in KX.items():
        for m in ("flip", "stable", "bal", "nat"): assert abs(est(a, m)[0] - X["arms"][k][m][0]) < 0.06, ("xj_report.json differs", a, m, est(a, m)[0], X["arms"][k][m][0])
    for a, others in (("joint", ("jointperm", "sonnet", "haiku", "true", "pool", "rule")), ("seq", ("seqperm", "sonnet", "true", "pool", "joint"))):
        for b in others:
            for m, t in (("bal", "Bal"), ("flip", "Flip"), ("stable", "Stable"), ("nat", "Nat")): put3(NM[a] + "Vs" + NM[b] + t, dif(a, b, m))
        for m, t in (("bal", "Bal"), ("nat", "Nat")): e = est(a, m); put(NM[a] + t + "Lo", e[1]); put(NM[a] + t + "Hi", e[2])
        e = est(a, "flip", keep=nop); put(NM[a] + "FlipRuleWrong", e[0]); put(NM[a] + "FlipRuleWrongLo", e[1]); put(NM[a] + "FlipRuleWrongHi", e[2]); put(NM[a] + "FlipRuleRight", est(a, "flip", keep=okp)[0])
        put3(NM[a] + "VsTrueFlipRuleWrong", dif(a, "true", "flip", keep=nop)); put3(NM[a] + "VsRuleFlipAll", dif(a, "rule", "flip"))
    put3("PoolVsPoolPermStable", dif("pool", "poolperm", "stable")); put3("PoolVsSonnetNat", dif("pool", "sonnet", "nat")); put3("PoolVsSonnetBal", dif("pool", "sonnet", "bal"))
    for m, t in (("bal", "Bal"), ("nat", "Nat")): e = est("pool", m); put("Pool" + t + "Lo", e[1]); put("Pool" + t + "Hi", e[2])
    e = est("sonnet", "nat"); put("SonnetNatLo", e[1]); put("SonnetNatHi", e[2]); put("PoolSeedsN", len(ARMS["pool"]), intg=True)
    P1, P2 = X["primary"]["P1 JT - JP, bal"], X["primary"]["P2 JT - Sonnet, nat"]
    for k, o, a, b, m in (("PrimOne", P1, "joint", "jointperm", "bal"), ("PrimTwo", P2, "joint", "sonnet", "nat")):
        assert abs(o["est"][0] - dif(a, b, m)[0]) < 0.06 and abs(o["est"][1] - dif(a, b, m)[1]) < 0.06 and abs(o["est"][2] - dif(a, b, m)[2]) < 0.06, ("primary comparison differs from the registered report", k)
        M[k + "P"] = ("%.3f" % o["p_holm"]) if o["p_holm"] >= 0.001 else "<0.001"; M[k + "Supported"] = "yes" if o["supported"] else "no"
    wd = val("joint", "nat", DRAW) - val("sonnet", "nat", DRAW); put("JointAheadNatDrawsPct", 100 * float(np.mean(wd > 0)), nd=0)
    if dif("joint", "sonnet", "stable")[0] < 0 < dif("joint", "sonnet", "flip")[0]: be2 = breakeven("joint", "sonnet"); put("JointBreakSonnet", be2[0], nd=0); put("JointBreakSonnetLo", be2[1], nd=0); put("JointBreakSonnetHi", be2[2], nd=0)
    RT = X["retention"]
    for k, t in (("pool only (V14439)", "RetPool"), ("JT joint", "RetJoint"), ("ST pool then group questions", "RetSeq"), ("JP joint, group answers permuted", "RetJointPerm"), ("untrained", "RetBase"), ("pool only, permuted (P14439)", "RetPoolPerm")): put(t, RT[k]["macro"][0])
    for k, t in (("JT joint - pool only", "RetJointVsPool"), ("ST pool then group questions - pool only", "RetSeqVsPool")): put3(t, RT[k])
    json.dump(dict(P1=P1, P2=P2, joint_vs_sonnet={m: dif("joint", "sonnet", m) for m in ("flip", "stable", "bal", "nat")}, seq_vs_joint={m: dif("seq", "joint", m) for m in ("flip", "stable", "bal", "nat")}), open(P + "generated/pt2_joint_checks.json", "w"), indent=1)
    ci2 = lambda e: f"{e[0]:.1f} {{\\scriptsize[{e[1]:.1f}, {e[2]:.1f}]}}"
    JR = (("sonnet", "Claude Sonnet~5.5, closed-book", None), ("haiku", "Claude Haiku~5.5, closed-book", None), None, ("true", "Group questions only", None), ("pool", "Pool only", "pool only (V14439)"), ("poolperm", "\\quad answers permuted", "pool only, permuted (P14439)"), None,
          ("joint", "\\ours Pool and group questions", "JT joint"), ("jointperm", "\\quad group answers permuted", "JP joint, group answers permuted"), ("seq", "Pool, then group questions", "ST pool then group questions"), ("seqperm", "\\quad group answers permuted", "SP pool then permuted group answers"))
    jo = []
    for r in JR:
        if r is None: jo.append("\\midrule"); continue
        a, lab, rk = r; bold = (lambda t: "\\best{" + t + "}") if a == "joint" else (lambda t: t)
        jo.append(f"{lab} & {len(ARMS[a])} & {est(a, 'flip')[0]:.1f} & {est(a, 'stable')[0]:.1f} & {bold(ci2(est(a, 'bal')))} & {bold(ci2(est(a, 'nat')))} & {est(a, 'chgflip')[0]:.1f} & {est(a, 'chgstable')[0]:.1f} & " + (f"{RT[rk]['macro'][0]:.1f}" if rk and rk in RT else "") + " \\\\")
    open(P + "generated/tab_joint.tex", "w").write("% written by scripts/pt2_context.py\n" + "\n".join(jo) + "\n\\bottomrule\n")
# counts
put("FlipN", len(PR["flip"]), intg=True); put("StableN", len(PR["stable"]), intg=True); put("ClustersN", len(CL), intg=True)
put("EntN", len({x["meta"]["start"] for k in S for x in S[k]}), intg=True); put("GroupingsN", len({x["meta"]["mod"] for k in S for x in S[k]}), intg=True)
put("CondPct", 100 * np.mean([x["meta"]["kind"] == "cond" for k in S for x in S[k]])); put("TrainQN", len(TR["flip"]) + len(TR["stable"]), intg=True)
put("TrainEntN", len({x["meta"]["start"] for k in TR for x in TR[k]}), intg=True); put("SeedsN", len(SEEDS), intg=True)
for f, t in (("pick3", "Pick"), ("cmp", "Cmp"), ("size", "Size"), ("evid", "Evid")): put("N" + t, sum(v[0]["meta"]["form"] == f for v in PR["flip"].values()), intg=True)
assert all(k.isalpha() for k in M), "macro names hold letters only"
assert len(PR["flip"]) == len(PR["stable"]) and all(sum(v[0]["meta"]["form"] == f for v in PR["flip"].values()) == sum(v[0]["meta"]["form"] == f for v in PR["stable"].values()) for f in PAIRF)
# ---- every qualitative statement of the text
T = lambda b, m: dif("true", b, m)
assert T("perm", "bal")[1] > 0, "text: true answers beat permuted answers on the balanced score (pre-registered primary comparison)"
assert T("rule", "bal")[1] > 0, "text: the trained model is above the entity-blind group rule on the balanced score"
assert T("rule", "flip")[1] < 0 < T("rule", "flip")[2] or T("rule", "flip")[2] < 0, "text: on flip pairs the model is not above the group rule"
assert T("rule", "stable")[1] > 0, "text: the gain over the rule is on stable pairs"
assert T("sonnet", "flip")[1] > 0 and T("sonnet", "stable")[2] < 0, "text: above Sonnet on flip pairs and below it on stable pairs"
assert est("sonnet", "chgflip")[0] < 20 and est("sonnet", "chgstable")[0] < 20, "text: Sonnet rarely changes its answer with the group"
assert est("fliptrue", "chgstable")[0] > 60, "text: trained on flip pairs alone the model changes its answer on most stable pairs"
assert est("base", "bal")[0] < est("perm", "bal")[0] < est("true", "bal")[0]
assert T("sonnet", "bal")[1] > 0, "text: above Sonnet on the balanced score"
assert T("sonnet", "nat")[2] < 0, "text: at the cohort's share of stable pairs Sonnet stays ahead"
assert T("rule", "when")[1] > 0 and est("sonnet", "when")[0] < 55, "text (exploratory): the model changes its answer on flip pairs more than on stable pairs, beyond the rule"
assert est("true", "flip", keep=nop)[0] < est("true", "flip", keep=okp)[0], "text: flip pairs the rule gets wrong are harder for the model"
open(P + "generated/pt2_context_checks.json", "w").write(json.dumps(dict(true_vs_sonnet_bal=T("sonnet", "bal"), true_vs_haiku_bal=T("haiku", "bal"), true_vs_rule_when=T("rule", "when"), seed_balanced=seedbal), indent=1))
open(P + "generated/numbers_context.tex", "w").write("% written by scripts/pt2_context.py\n" + "".join(f"\\newcommand{{\\ncx{k}}}{{{v}}}\n" for k, v in M.items()))
# ---- appendix table: one row per arm
def ci(e): return f"{e[0]:.1f} {{\\scriptsize[{e[1]:.1f}, {e[2]:.1f}]}}"
ROWS = (("sonnet", "Claude Sonnet~5.5, closed-book"), ("haiku", "Claude Haiku~5.5, closed-book"), ("sonnetold", "Claude Sonnet~4.6, closed-book"), ("haikuold", "Claude Haiku~4.5, closed-book"), ("base", "Qwen2.5-7B"), ("rule", "Group rule, no entity"), None,
        ("fliptrue", "Post-trained, flip pairs only$^{\\dagger}$"), ("flipperm", "\\quad answers permuted$^{\\dagger}$"), None, ("true", "\\ours Post-trained, flip and stable pairs"), ("perm", "\\quad answers permuted"))
out = []
for r in ROWS:
    if r is None: out.append("\\midrule"); continue
    a, lab = r
    if a not in ARMS: continue
    bold = (lambda s: "\\best{" + s + "}") if a == "true" else (lambda s: s)
    out.append(f"{lab} & {est(a, 'flip')[0]:.1f} & {est(a, 'stable')[0]:.1f} & {bold(ci(est(a, 'bal')))} & " + " & ".join(f"{est(a, 'flip', form=f)[0]:.1f}/{est(a, 'stable', form=f)[0]:.1f}" for f in PAIRF)
               + f" & {est(a, 'chgflip')[0]:.1f} & {est(a, 'chgstable')[0]:.1f} \\\\")
open(P + "generated/tab_context.tex", "w").write("% written by scripts/pt2_context.py\n" + "\n".join(out) + "\n\\bottomrule\n")     # the rule sits in this file: an input right before a rule breaks the table
print("written", len(M), "macros; balanced:", {a: round(est(a, "bal")[0], 1) for a in ARMS}, "| true minus perm", [round(x, 1) for x in T("perm", "bal")], "| minus rule", [round(x, 1) for x in T("rule", "bal")], "| minus Sonnet", [round(x, 1) for x in T("sonnet", "bal")])
