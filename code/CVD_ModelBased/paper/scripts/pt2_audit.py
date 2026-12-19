#!/usr/bin/env python3
"""Numbers of the design-choice and sensitivity appendix of the post-training paper (audit of 2026-12-12). Nothing is typed by hand.
Reads (rwe_ukb_expansion_20261130/):
  downstream/out/cov_robust.json        x91_cov_robust.py       verdicts under the worst-case SE of a difference (audit D2)
  downstream/out/em_timing.json         x93_em_timing.py        drug effect modification and the timing of the modifier (D3)
  downstream/out/finngen_strict.json    e33_finngen_strict.py   FinnGen answers under the UK Biobank evidence thresholds (D5)
  aou_v5x/out_v2/canon_sensitivity.json a23_canon_sensitivity.py  All of Us scores by canonical entity overlap (D1)
  aou_v5x/out_v2/direction_check.json   a01_direction_check.py  wording against stored answer, criterion read from the wording alone (D7)
  downstream/out/frontier_reparse.json  x90_frontier_reparse.py strict answer parser for the frontier replies (S10)
  CVD_ModelBased/toolbox/toolbox2.py    the default sample cap of the Cox tool, read from its signature text (D4)
Writes acl2027_rwe_posttrain_v2/generated/numbers_audit.tex (macros \\nau*). Usage: python3 scripts/pt2_audit.py"""
import json, os, re
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/acl2027_rwe_posttrain_v2/"; R = "/path/to/workspace/rwe_ukb_expansion_20261130/"
M = {}
def put(k, v, nd=1, intg=False, sign=False):
    assert k not in M, k
    M[k] = f"{int(round(v)):,}" if intg else (("+" if round(v, nd) >= 0 else "$-$") + f"{abs(v):.{nd}f}") if sign else f"{v:.{nd}f}"
# ---------------------------------------------------------------- D2: the SE of a difference
C = json.load(open(R + "downstream/out/cov_robust.json")); c = C["counts"]; T = [k for k in c if k.startswith("test|")]
put("CovTestN", sum(c[k]["n"] for k in T), intg=True); put("CovOppN", C["opposite_sign_components"]["test|within"] + C["opposite_sign_components"]["test|cross"], intg=True)
put("CovRobustPct", 100 * sum(c[k]["robust"] for k in T) / sum(c[k]["n"] for k in T)); put("CovRobustMinPct", min(c[k]["robust_pct"] for k in T)); put("CovRobustMaxPct", max(c[k]["robust_pct"] for k in T))
for f, fn in (("within", "W"), ("cross", "X")):
    for s, sn in (("all", "All"), ("robust", "Rob"), ("fragile", "Fra")):
        r = C["scores"][f"ukb_test_{f}|{s}"]; put(f"Cov{fn}{sn}DirN", r["n_dir"], intg=True); put(f"Cov{fn}{sn}N", r["n"], intg=True)
        for m, mn in (("base", "Base"), ("sft", "Sft")): put(f"Cov{fn}{sn}{mn}Fc", r[m]["forced_choice"]); put(f"Cov{fn}{sn}{mn}Three", r[m]["three_option"])
for fn in ("W", "X"):
    g = lambda s: float(M[f"Cov{fn}{s}SftFc"]) - float(M[f"Cov{fn}{s}BaseFc"])
    assert g("Rob") > 10 and g("All") > 10 and float(M[f"Cov{fn}RobSftFc"]) >= float(M[f"Cov{fn}AllSftFc"]), "text: the gain holds on the robust verdicts and scores there are not lower"
# ---------------------------------------------------------------- D3: timing of the modifier
E = json.load(open(R + "downstream/out/em_timing.json")); t = E["sets"]["sub_test"]
put("EmtBeforePct", E["first_prescriptions"]["before_pct"]); put("EmtAffTestN", t["affected"], intg=True); put("EmtTestN", t["n"], intg=True)
put("EmtAffBankN", sum(E["bank"][v][s]["affected"] for v in E["bank"] for s in ("train", "val", "test")), intg=True); put("EmtBankN", sum(E["bank"][v][s]["n"] for v in E["bank"] for s in ("train", "val", "test")), intg=True)
put("EmtMaxFc", E["max_abs_change_forced_choice"]); put("EmtMaxThree", E["max_abs_change_three_option"]); assert E["max_abs_change_forced_choice"] < 1 and E["max_abs_change_three_option"] < 1, "text: less than one point"
# ---------------------------------------------------------------- D4: the sample cap of the Cox tool (stated, not re-estimated)
src = open("/path/to/workspace/CVD_ModelBased/toolbox/toolbox2.py").read(); cap = int(re.search(r"def cox\(.*?max_n=(\d+)\)", src).group(1)); put("CoxCap", cap, intg=True)
F = json.load(open(P + "generated/pt2_fmt.json")) if os.path.exists(P + "generated/pt2_fmt.json") else {}
# ---------------------------------------------------------------- D5: FinnGen under the UK Biobank thresholds
G = json.load(open(R + "downstream/out/finngen_strict.json")); put("FinN", G["counts"]["total"]["n"], intg=True); put("FinBelowN", G["counts"]["total"]["z_below_3p5"], intg=True); put("FinStrictN", G["counts"]["total"]["strict"], intg=True)
for f, fn in (("fin_within", "W"), ("fin_cross", "X")):
    for s, sn in (("all", "All"), ("strict", "Str")):
        for m, mn in (("base", "Base"), ("ukbmimic", "Um")): put(f"Fin{fn}{sn}{mn}Fc", G["scores"][f"{f}|{s}"][m][0])
    assert float(M[f"Fin{fn}StrUmFc"]) - float(M[f"Fin{fn}StrBaseFc"]) > 5 and float(M[f"Fin{fn}StrUmFc"]) >= float(M[f"Fin{fn}AllUmFc"]) - 0.5, "text: the gain of the model trained on UK Biobank and MIMIC-IV holds on the strict subset"
# ---------------------------------------------------------------- D1: canonical entities in All of Us
A = json.load(open(R + "aou_v5x/out_v2/canon_sensitivity.json")); L = A["levels"]
put("CanAliasTestN", sum(L[d].get("alias", 0) for d in L), intg=True); put("CanLinkedTestN", sum(L[d].get("linked", 0) for d in L), intg=True); put("CanTestN", sum(sum(L[d].values()) for d in L), intg=True)
put("CanLinkedPct", 100 * sum(L[d].get("linked", 0) for d in L) / sum(sum(L[d].values()) for d in L))
for d, dn in (("pick", "Pick"), ("pair", "Pair"), ("number", "Num")):
    for s, sn in (("clean", "Clean"), ("canonical", "Canon"), ("linked_only", "Linked")):
        put(f"Can{dn}{sn}N", A["units"][f"{d}|{s}"][0], intg=True)
        for m, mn in (("base", "Base"), ("aou", "Aou")): put(f"Can{dn}{sn}{mn}", A["scores"][f"{d}|{s}"][m])
        if d != "number": put(f"Can{dn}{sn}RuleAny", A["rule"][f"{d}|{s}"]["any"])
    g = A["gain_vs_base"][f"{d}|canonical"]["aou"]; put(f"Can{dn}CanonGain", g[0], sign=True); put(f"Can{dn}CanonGainLo", g[1], sign=True); put(f"Can{dn}CanonGainHi", g[2], sign=True); assert g[1] > 0, "text: the gain on canonical-clean questions excludes zero"
u = A["units"]["pick|drugpair_classes_seen_0"]; put("CanNewClassN", u[0], intg=True)
# ---------------------------------------------------------------- D7: wording against answer
D = json.load(open(R + "aou_v5x/out_v2/direction_check.json")); put("DirN", D["n_choice"], intg=True); assert D["unparsed"] == 0 and sum(D["disagree"].values()) == 0, "text: no question disagrees"
# ---------------------------------------------------------------- S10: frontier parser
FR = json.load(open(R + "downstream/out/frontier_reparse.json")); rwe = [k for k in FR if k not in ("frontier_v3_calls.jsonl", "frontier_calls.jsonl")]
put("ParseCallsN", sum(FR[k]["n"] for k in rwe), intg=True); put("ParseMovedN", sum(FR[k].get("moved for re-asking", 0) for k in rwe), intg=True)
put("ParseMovedPct", 100 * sum(FR[k].get("moved for re-asking", 0) for k in rwe) / sum(FR[k]["n"] for k in rwe), nd=2)
# ---------------------------------------------------------------- R01 / R04 / T1-T3: the RL redo (graded/g36_fx_report.py). The report exists only when all 15 runs are complete
FXP = R + "graded/out/fx_report.json"
if os.path.exists(FXP):
    FX = json.load(open(FXP)); put("FxRunsN", len(FX["receipts"]), intg=True)
    for g, gn in (("top", "Top"), ("alld", "Alld")):
        for sp, spn in (("test", "Test"), ("val", "Val")):
            for f, fn in (("within", "W"), ("cross", "X")):
                for st, stn in (("half", ""), ("strict", "Strict")):
                    key = f"{g}|{sp}|{f}|{st}"; sc = FX["scores"][key]; df = FX["diffs"][key]; nm = f"Fx{gn}{spn}{fn}{stn}"
                    if not stn: put(nm + "N", sc["n"], intg=True)
                    for k, kn in (("start", "Start"), ("sup", "Sup"), ("rl", "Rl"), ("perm", "Perm")):
                        if k in sc: put(nm + kn, sc[k]["mean"])
                    for k, kn in (("rl-sup", "RlSup"), ("rl-perm", "RlPerm"), ("perm-sup", "PermSup"), ("sup-start", "SupStart"), ("rl-start", "RlStart")):
                        if k in df:
                            put(nm + kn, df[k][0], nd=2, sign=True); put(nm + kn + "Lo", df[k][1], nd=2, sign=True); put(nm + kn + "Hi", df[k][2], nd=2, sign=True)
                            M[nm + kn + "Clear"] = "1" if df[k][1] > 0 or df[k][2] < 0 else "0"
        for k, kn in (("start", "Start"), ("sup", "Sup"), ("rl", "Rl"), ("perm", "Perm")):
            v = FX["scores"][f"{g}|numeric"].get(k)
            if v: put(f"Fx{gn}Num{kn}", sum(v) / len(v))
open(P + "generated/numbers_audit.tex", "w").write("".join(f"\\newcommand{{\\nau{k}}}{{{v}}}\n" for k, v in sorted(M.items())))
print(len(M), "macros"); print({k: M[k] for k in ("CovRobustPct", "CovWRobSftFc", "CovXRobSftFc", "EmtBeforePct", "EmtMaxFc", "CoxCap", "FinBelowN", "FinWStrUmFc", "CanAliasTestN", "CanLinkedPct", "CanPickCanonGain", "DirN", "ParseMovedN", "ParseCallsN")})
