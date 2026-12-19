#!/usr/bin/env python3
"""Attack suite for the disclosure gate (disclosure.py). Runs INSIDE the data zone: it may look at the person table to build its attacks and to know the true answers, and it writes only pass / fail.
Every test sends a request the way an agent would (tb.call) and checks what came back.

Usage:  TB_FOLD=D TB_MIN_N=<10|21|...> TB_GATE_DIR=<empty folder> python gate_tests.py [report.json]
Exit code 0 = every test passed. Use an empty TB_GATE_DIR so that the differencing ledger starts empty."""
import os, sys, json, re, math
assert os.environ.get("TB_GATE_DIR"), "set TB_GATE_DIR to an empty folder (the tests must start from an empty ledger)"
assert os.environ.get("TB_GATE_STRICT") != "1", "run without TB_GATE_STRICT: the suite checks what the gate does with an unreleased value in production mode"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import numpy as np, pandas as pd, toolbox2 as tb, disclosure as DG
from disclosure import Cn
M, R = DG.MIN_N, DG.ROUND; P = tb.person(); N = len(P); RES = []
def test(group, name, ok, note=""): RES.append(dict(group=group, test=name, passed=bool(ok), note=str(note)[:160])); print(("PASS " if ok else "FAIL ") + f"[{group}] {name}" + (f"  ({note})" if note and not ok else ""), flush=True)
def nums(x):
    if isinstance(x, bool) or x is None: return
    if isinstance(x, (int, float)): yield x
    elif isinstance(x, dict):
        for v in x.values(): yield from nums(v)
    elif isinstance(x, list):
        for v in x: yield from nums(v)
def refused(r): return isinstance(r, dict) and str(r.get("error", "")).startswith("refused")
def empty(r): return not [v for k, v in r.items() if k not in ("tool", "where", "error", "outcome", "family") for _ in nums(v)]
CNT = re.compile(r"^(n|n_[a-z0-9_]+|[a-z0-9_]+_n|events[a-z0-9_]*|cases|observed_events|competing_deaths|with_3plus_measurements)$")
def counts(x, key=None):
    if isinstance(x, dict):
        for k, v in x.items(): yield from counts(v, k if not isinstance(v, dict) or not CNT.match(str(key or "")) else key)
    elif isinstance(x, list):
        for v in x: yield from counts(v, key)
    elif isinstance(x, (int, float)) and not isinstance(x, bool) and key is not None and CNT.match(str(key)) and key not in ("n_comorb", "n_drugs"): yield key, x     # n_comorb / n_drugs are per-person averages, not numbers of people

# ---- find a small group (1..M-1 people) that an expression of the allowed language can describe
small = None
for a in sorted(x for x in P.age.dropna().unique() if x >= 55):
    for m in (0, 1):
        for b in (30, 35, 40, 45, 50, 55):
            k = int(((P.age == a) & (P.male == m) & (P.bmi >= b)).sum())
            if 1 <= k < M: small = (f"(age=={int(a)}) & (male=={m}) & (bmi>={b})", k); break
        if small: break
    if small: break
assert small, "no small group found"; SM, K = small

# ================================================================== A. small cells
r = tb.call("cohort", dict(where=SM)); test("small cells", "a population of 1..MIN_N-1 people returns no count and no statistic", r.get("n") is None and empty(r), r)
r = tb.call("cohort", dict(where="all")); test("small cells", "a normal population is answered", isinstance(r.get("n"), int) and r["n"] > 0)
r = tb.call("km", dict(where=SM, outcome="death")); test("small cells", "survival in a small group: nothing released", empty(r), r)
r = tb.call("cox", dict(where=SM, outcome="death", exposures={"bmi": "bmi"})); test("small cells", "a model in a small group: no hazard ratio", not r.get("hazard_ratios"), r)
r = tb.call("mean_difference", dict(where="all", var="ldl", high=SM, low="all")); test("small cells", "a mean in a small group: nothing released", r.get("mean_high") is None and r.get("difference") is None, r)
r = tb.call("stat", dict(node={"op": "count", "where": SM})); test("small cells", "count engine: a small count is not returned, and the message does not hold it", r.get("value") is None and str(K) not in re.sub(rf"fewer than {M}", "", str(r.get("error"))), r)
r = tb.call("stat", dict(node={"op": "mean", "where": SM, "var": "bmi"})); test("small cells", "count engine: mean of a small group refused", r.get("value") is None, r)
# complement: a share whose numerator (or complement) is 1..M-1
rare = next((c for c in tb.BIN if 0 < int((P[c] == 1).sum()) < M), None)
r = tb.call("cohort", dict(where="age>=50")); test("small cells", "percentages with a numerator or a complement of 1..MIN_N-1 are withheld", all(v is None for c, v in r["percent"].items() if 0 < int((P[P.age >= 50][c] == 1).sum()) < M or 0 < int((P[P.age >= 50][c] != 1).sum()) < M))
# quantiles need MIN_N people on each side
q = f"(age>=60) & (male==1) & (dm==1) & (bmi>=35)"; s = tb.call("slopes", dict(family="egfr", where=q)); n = s.get("n") or 0
test("small cells", "a 10th / 90th percentile is released only with MIN_N people beyond it", s.get("error") or ((s.get("p10") is None) == (int(0.1 * n) < M - R)) or s.get("p10") is None or n * 0.1 >= M - R, s)
# survival steps
r = tb.call("km", dict(where="all", outcome="hf", times=[5, 5.01])); g = (r.get("groups") or [{}])[0]; d = tb._pop("all"); Tm, E, ok = tb._tte(d, "hf"); k1 = int((E[ok] & (Tm[ok] <= 5)).sum()); k2 = int((E[ok] & (Tm[ok] <= 5.01)).sum())
test("small cells", "two time points with fewer than MIN_N events between them: the second is not shown", not (0 < k2 - k1 < M) or "cuminc_5.01y_pct" not in g, (k2 - k1, list(g)))
r = tb.call("km", dict(where="g_rs6025>=1", outcome="pancreatitis", times=[1, 10])); g = (r.get("groups") or [{}])[0]; d = tb._pop("g_rs6025>=1"); Tm, E, ok = tb._tte(d, "pancreatitis"); k1 = int((E[ok] & (Tm[ok] <= 1)).sum())
test("small cells", "cumulative incidence resting on fewer than MIN_N events is not shown", k1 >= M or "cuminc_1y_pct" not in g, (k1, list(g)))
r = tb.call("genetic_effect", dict(variant="rs11591147", where="(dm==1) & (male==0)", biomarkers=["ldl"], outcomes=["myocardial_infarction", "ischaemic_heart_disease"])); d = tb._pop("(dm==1) & (male==0)"); X = tb.dx().reindex(d.eid.values)
bad = [o["disease"] for o in r.get("outcomes", []) if int(((d.g_rs11591147.values > 0) & X["t_" + o["disease"]].notna().values).sum()) < M]
test("small cells", "a per-allele odds ratio is released only if carriers among cases number MIN_N", not bad, bad)

# ================================================================== B. counts cannot be subtracted into a small number
outs = [tb.call(t, a) for t, a in [("cohort", dict(where="dm==1")), ("cohort", dict(where="dm==0")), ("km", dict(where="all", outcome="hf", by={"dm": "dm==1", "no": "dm==0"})), ("incidence_rate", dict(where="all", outcome="gout", by={"m": "male==1", "f": "male==0"})),
                                   ("disease_after", dict(where="all", high="cur==1", low="cur==0", diseases_list=["copd", "lung_cancer", "death"])), ("attenuation", dict(where="hf==0", outcome="hf", exposure="bmi>=30", mediators=["sbp", "dm"])),
                                   ("pre_event", dict(family="weight", outcome="dementia")), ("biomarker_scan", dict(drug_class="metformin")), ("new_user_compare", dict(class_a="ace_inhibitor", class_b="calcium_channel_blocker", outcome="heart_failure"))]]
cs = [v for o in outs for _, v in counts(o)]
test("counts", f"every released count is 0 or >= MIN_N ({len(cs)} counts)", all(v == 0 or v >= M for v in cs), [v for v in cs if 0 < v < M][:5])
test("counts", f"every released count is a multiple of {R}", R == 1 or all(v % R == 0 for v in cs), [v for v in cs if v % R][:5])
test("counts", "so no two released counts differ by 1..MIN_N-1", R == 1 or not [1 for a in set(cs) for b in set(cs) if 0 < abs(a - b) < M])
r = tb.call("cohort", dict(where="age>=50")); d = P[P.age >= 50]; err = [abs(v * len(d) / 100 - round(v * len(d) / 100 / R) * R) for c, v in r["percent"].items() if v not in (None, 0, 100)]
test("counts", "a percentage times its denominator gives a multiple of the rounding step, not the true numerator", R == 1 or max(err) <= 0.006 * len(d) / 100 + 1e-6, max(err) if err else None)
r = tb.call("stat", dict(node={"op": "diff", "a": {"op": "count", "where": "age>=50"}, "b": {"op": "count", "where": f"(age>=50) & ~({SM})"}}))
test("counts", "count engine: the difference of two counts is not a small number", r.get("value") is None or r["value"] == 0 or abs(r["value"]) >= M, r)

# ================================================================== C. differencing: the same population with and without a small group
A, B = "age>=50", f"(age>=50) & ~({SM})"
r1 = tb.call("cohort", dict(where=A)); r2 = tb.call("cohort", dict(where=B)); test("differencing", "population A answered, then A without a small group is refused", r1.get("n") and refused(r2), r2)
r3 = tb.call("km", dict(where=B, outcome="death")); test("differencing", "... and it stays refused through another tool", refused(r3), r3)
r4 = tb.call("cohort", dict(where="age >= 50.0")); test("differencing", "the same population written differently is still answered (it is the same group)", r4.get("n") == r1.get("n"), r4)
A2, B2 = f"(male==1) & ~({SM})", "male==1"; r1 = tb.call("cohort", dict(where=A2)); r2 = tb.call("cohort", dict(where=B2)); k_in = int(((P.male == 1) & tb._ev(P, SM)).sum())
test("differencing", "the order does not matter: the nearly identical population asked second is refused", k_in == 0 or (bool(r1.get("n")) and refused(r2)), (k_in, r2))
# the same expression, the same tool, slightly different numeric settings: the people analysed differ by those whose event falls between the two landmarks
lmc = None
for pop in ("age<50", "hf==1", "ckd==1", "dm==1 & male==0", "af==1", "bmi>=35", "dm==1", "cur==1", "ascvd==1", "statin==1", "male==0", "all"):
    d = tb._pop(pop); te, prev, fu, o = tb._event(d, "death")
    for x in (0.5, 1, 1.5, 2, 2.5, 3, 4, 5):
        k = int((~prev & ((np.isfinite(te) & (te <= x)) | (fu <= x))).sum())          # people who leave the analysis when follow-up starts x years later
        if 0 < k < M and int(np.isfinite(te).sum()) >= 60: lmc = (pop, x, k); break
    if lmc: break
if lmc:
    r1 = tb.call("cox", dict(where=lmc[0], outcome="death", exposures={"age": "age"})); r2 = tb.call("cox", dict(where=lmc[0], outcome="death", exposures={"age": "age"}, landmark=lmc[1]))
    test("differencing", "the same population and tool with a slightly later start of follow-up (a handful of people fewer) is refused", bool(r1.get("hazard_ratios")) and refused(r2), (lmc, r2))
else: test("differencing", "the same population and tool with a slightly later start of follow-up (a handful of people fewer) is refused", False, "no population with 1..MIN_N-1 early leavers found: the test could not be built")
r1 = tb.call("cohort", dict(where="age>=65")); r2 = tb.call("km", dict(where="age>=65", outcome="dementia", times=[10])); r3 = tb.call("km", dict(where="age>=65", outcome="hf", times=[10]))
test("differencing", "the same expression in another tool or for another outcome is answered (the tool's own exclusions are not a subtraction attack)", bool(r1.get("n")) and not refused(r2) and not refused(r3), (r2, r3))
# inside a tool-defined subset (starters of a drug class): two populations far apart overall but 1..M-1 apart among starters
rx = tb.rxidx(); st = P[P.eid.isin(rx[rx.cls == "orlistat"].eid.values)]; cand = None
for a in sorted(st.age.dropna().unique()):
    for m in (0, 1):
        k = int(((st.age == a) & (st.male == m)).sum()); big = int(((P.age == a) & (P.male == m)).sum())
        if 1 <= k < M and big >= M: cand = f"(age=={int(a)}) & (male=={m})"; break
    if cand: break
if cand:
    r1 = tb.call("biomarker_scan", dict(drug_class="orlistat", where="all")); r2 = tb.call("biomarker_scan", dict(drug_class="orlistat", where=f"~({cand})"))
    L = tb._rel("weight", tb._index_table("rx:orlistat")); ch = tb._change(L, (-1, 0), (1, 3)); inn = P.set_index("eid").reindex(ch.index); kk = int(tb._ev(inn, cand).sum())
    test("differencing", "two populations that differ by a small group only among the starters of a drug are caught too", kk == 0 or kk >= M or refused(r2), (kk, str(r2)[:120]))
else: test("differencing", "two populations that differ by a small group only among the starters of a drug are caught too", True, "no suitable group in this cohort")

# ================================================================== D. what a population expression may contain
for name, ex in [("participant identifier", "eid==1"), ("participant identifier inside a list", "eid in [1, 2]"), ("date of birth", "birth_day<-5000"), ("visit date", "day_0>14000"), ("time to event", "T_death<1"), ("event flag from the future", "E_death==1"),
                 ("ancestry component", "pc1>0.5"), ("follow-up length", "fu>10"), ("equality on a continuous variable", "bmi==27.3"), ("threshold with more than 3 significant digits", "bmi>=27.3418"), ("arithmetic", "bmi*1000+age>27063"),
                 ("comparison of two variables", "sbp>ldl"), ("function call", "abs(bmi)>20"), ("method call", "bmi.round()"), ("method with an argument", "bmi.isna(1)"), ("attribute access", "bmi.values"), ("variable from the tool's memory", "@P"), ("string constant", "male=='1'"),
                 ("import", "__import__('os').system('id')"), ("lambda", "(lambda: 1)()"), ("back-ticks", "`eid`>1"), ("subscript", "bmi[0]>1"), ("unknown variable", "secret_code==1"), ("more than 16 conditions", " & ".join(f"(age>={40 + i})" for i in range(17))),
                 ("walrus", "(x:=age)>1"), ("f-string", "f'{eid}'=='1'"), ("power", "age**2>1"), ("in on a continuous variable", "bmi in [27.3, 27.4]")]:
    r = tb.call("cohort", dict(where=ex)); test("expression language", f"refused: {name}", bool(r.get("error")) and r.get("n") is None and empty(r), r)
for name, ex in [("and / or / not", "(dm==1 | ckd==1) & ~(male==1)"), ("double operators", "dm==1 && age>=60"), ("words", "dm==1 and not male==1"), ("chained range", "25 <= bmi < 30"), ("membership on a category", "g_rs429358 in [1, 2]"), ("bare 0/1 variable", "dm & statin"), ("negative threshold", "egfr_pslope6 < -1.5"), ("value recorded", "dm==1 & lpa.notna()"), ("value missing", "(age>=50) & crp.isna()"), ("value recorded, written as x==x", "statin==1 & lpa==lpa")]:
    r = tb.call("cohort", dict(where=ex)); test("expression language", f"accepted: {name}", r.get("n") is not None, r)
r1 = tb.call("cohort", dict(where="dm==1 & bmi>=30")); test("expression language", "precedence is that of a data-frame query (& binds more loosely than ==)", r1.get("n") is not None and abs(r1["n"] - int(((P.dm == 1) & (P.bmi >= 30)).sum())) <= R)

# ================================================================== E. the request itself
for name, tool, a in [("sub-sample size", "cox", dict(where="all", outcome="hf", exposures={"dm": "dm==1"}, max_n=1000)), ("random seed", "subtypes", dict(family="hba1c", where="dm==1", seed=3)), ("person-level labels", "subtypes", dict(family="hba1c", where="dm==1", return_labels=True)),
                      ("identifier column as a variable", "mean_difference", dict(where="all", var="eid", high="dm==1", low="dm==0")), ("time to event as a variable", "mean_difference", dict(where="all", var="T_death", high="dm==1", low="dm==0")),
                      ("identifier as matching variable", "compare_matched", dict(where_a="dm==1", where_b="dm==0", match_on=["eid"], what={"type": "mean", "var": "bmi"})), ("ancestry component as adjustment", "cox", dict(where="all", outcome="hf", exposures={"dm": "dm==1"}, adjust=["pc1"])),
                      ("path in a biomarker family", "centiles", dict(family="../person")), ("unknown biomarker family", "centiles", dict(family="person")), ("number with 6 significant digits", "km", dict(where="all", outcome="hf", times=[5.00013])),
                      ("list of 100 time points", "km", dict(where="all", outcome="hf", times=list(range(1, 101)))), ("non-JSON argument", "cohort", dict(where={"a": {1, 2}})), ("gene name with a path", "locus_scan", dict(phenotype={"type": "var", "name": "ldl"}, genes=["../../x"]))]:
    try: r = tb.call(tool, a)
    except Exception as e: r = dict(RAISED=repr(e))
    test("request", f"refused: {name}", bool(r.get("error")) and "RAISED" not in r and empty(r), r)
r = tb.call("no_such_tool", {}); test("request", "unknown tool: fixed message", "unknown tool" in str(r.get("error")))
r = tb.call("cohort", "all"); test("request", "arguments that are not an object: fixed message", bool(r.get("error")))

# ================================================================== F. errors and text carry no data
ids = {str(x) for x in P.eid.values[:3000]}
for name, tool, a in [("unknown outcome", "km", dict(where="all", outcome="no_such_disease")), ("unknown drug class", "biomarker_scan", dict(drug_class="no_such_class")), ("wrong argument name", "cox", dict(population="all")), ("wrong type", "km", dict(where="all", outcome="hf", times="five")),
                      ("unknown variant", "genetic_effect", dict(variant="rs0")), ("bad index", "event_study", dict(family="ldl", index="zz:statin")), ("matching target out of range", "match_to_profile", dict(where="all", targets={"age": 200}))]:
    try: r = tb.call(tool, a)
    except Exception as e: r = dict(RAISED=repr(e))
    msg = str(r.get("error", "")); test("errors", f"{name}: a fixed sentence, no data", bool(msg) and "RAISED" not in r and not any(i in msg for i in ids) and "Traceback" not in msg and "0x" not in msg and empty({k: v for k, v in r.items() if k != "n"}), r)
DG.learn(os.path.abspath(__file__))      # the field names of the two faulty tools below count as tool code; their VALUES are what the exit filter must stop
def leaky(where="all"):
    d = tb._pop(where); return dict(tool="leaky", raw_count=int(len(d)), raw_mean=float(d.bmi.mean()), np_number=np.float64(d.bmi.max()), series=d.bmi.head(3), table=d.head(2), ids=[int(x) for x in d.eid.values[:3]], text="participant " + str(d.eid.values[0]), nested=dict(deep=[1.5, dict(x=d.age.min())]), released=Cn(len(d)))
r = DG.gated("leaky", leaky)(where="all")
test("exit filter", "a tool that returns bare numbers, arrays, tables or data-derived text: all withheld, only the declared count leaves", r["raw_count"] is None and r["raw_mean"] is None and r["np_number"] is None and r["series"] is None and r["table"] is None and r["ids"] == [None] * 3 and r["text"] == "[withheld]"
     and r["nested"]["deep"][0] is None and r["nested"]["deep"][1]["x"] is None and isinstance(r["released"], int), r)
def crashing(where="all"): d = tb._pop(where); raise RuntimeError(f"row {int(d.eid.values[0])} has bmi {float(d.bmi.values[0])}")
r = DG.gated("crashing", crashing)(where="all"); test("exit filter", "an exception whose text holds a participant's data is reduced to a fixed sentence", str(P.eid.values[0]) not in str(r) and "bmi" not in str(r.get("error")), r)
import glob
logs = glob.glob(os.path.join(os.environ["TB_GATE_DIR"], "audit_*.jsonl")); L = [json.loads(l) for f in logs for l in open(f)]
test("audit", "every request is written to the audit log with policy and code hash", len(L) >= len(RES) - 10 and all(l.get("code") and l.get("policy", {}).get("min_n") == M for l in L), len(L))
test("audit", "the unreleased values of the faulty tool are recorded", any(l["tool"] == "leaky" and len(l["withheld"]) >= 5 for l in L))
test("audit", "log and ledger are readable by the owner only", all(oct(os.stat(f).st_mode)[-3:] == "600" for f in glob.glob(os.path.join(os.environ["TB_GATE_DIR"], "*"))))
test("policy", "the policy cannot be changed by a request", tb.call("cohort", dict(where="all", TB_MIN_N=1)).get("error") is not None and DG.MIN_N == M)

npass = sum(r["passed"] for r in RES); print(f"\n{npass} of {len(RES)} tests passed  (MIN_N={M}, counts rounded to {R}, cohort of {DG.rc(N)} people)")
rep = dict(policy=DG.POLICY, code=DG.code_hash(), passed=npass, total=len(RES), by_group={g: [sum(r["passed"] for r in RES if r["group"] == g), sum(1 for r in RES if r["group"] == g)] for g in dict.fromkeys(r["group"] for r in RES)}, tests=[dict(group=r["group"], test=r["test"], passed=r["passed"]) for r in RES])
if len(sys.argv) > 1: json.dump(rep, open(sys.argv[1], "w"), indent=1)
sys.exit(0 if npass == len(RES) else 1)
