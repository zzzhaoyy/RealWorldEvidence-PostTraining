#!/usr/bin/env python3
"""Report on the exposure experiment (t50_build_exposure.py) and the effect-modification label controls (t51_build_em_controls.py), 2026-12-08.
Review memo 2.4: can cohort supervision move a model against its prior, and is what moves it tied to the entity?

A  Exposure. Half of the UK Biobank test entities (IN, 13 clusters) had their region-D evidence in training; the other half (OUT) never did. Test gold = regions H1 + H2
   (other people). Forced choice on directional UK Biobank test comparisons (asked option order, as in the paper), by exposure (all entities of the question IN / all OUT),
   on all such questions, PRIOR-WRONG questions (both other untrained backbones wrong), and the stricter subset where all three untrained backbones are wrong.
   These subsets use the original option order; they do not establish stable priors across prompt variants.
     XV  region-D verdicts of IN comparisons (true) vs exact-template, count-preserving label permutation (matched, primary) and reassigned evidence (perm).
         The matched control retains some entity signal in singleton and same-label groups. Reference = main SFT (sft_s0, sft_s1), no exposure.
     XF  region-D single-effect facts of the IN entities (true) vs facts of the image entities (perm); reference = sft_plusE (single-effect questions of training entities only).
   Reported: seed means and individual seeds, cluster-bootstrap intervals, true minus each control/reference, and descriptive IN-minus-OUT differences.
   IN verdict questions require usable region-D and donor evidence; OUT questions have no such filter. IN-minus-OUT is not a causal exposure estimate.
   One-entity form: the target rule's accuracy on the same questions is given (the entity-blind reference); two-entity form: 50.
B  Effect modification ('in which group of people is the effect stronger'), unseen entities. Forced choice on the directional sub_test questions for the untrained backbones,
   the arm with effect-modification questions in training (F_WXS), the same arm with those answers shuffled inside the family (emSHF) or permuted across entities (emEP),
   and the arm without such questions (F_WX). References: 'always the lower-risk group'; the commonest directional training answer of the same family, target and modifier
   (family and modifier when the target is new). Balanced accuracy inside (family, target, modifier) groups holds a rule that always selects the same semantic
   population within a group at 50; it does not guarantee 50 for an answer-position strategy because printed option order is not balanced in that calculation.
Aggregates only. Usage: python x91_exposure_report.py -> out/exposure_report.json"""
import json, os, re, collections, sys, argparse, hashlib
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; B = "/path/to/workspace/rwe_ukb_expansion_20261130/"
S = json.load(open(H + "suite.json")); T2 = json.load(open(D + "out/rl/table2.json")); SPL = json.load(open(B + "cpt_focus_v1/why_cpt/data/inject_split.json"))
IN, OUTE = set(SPL["in_entities"]), set(SPL["out_entities"]); J = {}
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--require-complete", action="store_true", help="Refuse a final report until every planned seed and control is present and valid.")
ap.add_argument("--check-only", action="store_true", help="Validate inputs and print completeness without replacing the report.")
args = ap.parse_args()
planned = {
    "XV_true": ["X_V_true_s0", "X_V_true_s1"], "XV_perm": ["X_V_perm_s0", "X_V_perm_s1"],
    "XV_ref": ["sft_s0", "sft_s1"], "XF_true": ["X_F_true_s0", "X_F_true_s1"],
    "XV_matched": ["X_V_matched_s0", "X_V_matched_s1"], "XV_matched_d2": ["X_V_matched_d2_s0"],   # d2 = second label draw (t51 --seed 20261210 --tag _d2), 2026-12-10
    "XF_perm": ["X_F_perm_s0", "X_F_perm_s1"], "XF_ref": ["sft_plusE", "sft_plusE_s1"],
    "EM": ["div_F_WXS", "div_F_WXS_s1"], "noEM": ["div_F_WX", "div_F_WX_r1"],
    "emSHF": ["div_F_WXS_emSHF_s0", "div_F_WXS_emSHF_s1"],
    "emEP": ["div_F_WXS_emEP_s0", "div_F_WXS_emEP_s1"],
    "base": ["base", "base14", "base_q3"],
}
required_ids = {
    "exposure": {x["id"] for x in S if x["core"] and x["set"] in ("ukb_test_within", "ukb_test_cross") and x["gold"] != 2},
    "EM": {x["id"] for x in S if x["core"] and x["set"] == "sub_test"},
}
required_by_run = collections.defaultdict(set)
for arm, runs in planned.items():
    req = required_ids["exposure"] if arm.startswith("X") else required_ids["EM"]
    if arm == "base": req = required_ids["exposure"] | required_ids["EM"]
    for run in runs: required_by_run[run].update(req)
manifest = {}; missing = []
for run, required in sorted(required_by_run.items()):
    path = H + f"out/{run}.json"
    if not os.path.exists(path): missing.append(run); continue
    raw = open(path, "rb").read(); d = json.loads(raw)
    ids = d["ids"]
    assert len(ids) == len(set(ids)), f"{run}: duplicate evaluation IDs"
    assert len(ids) == len(d["s0"]) == len(d["pred"]), f"{run}: unequal output lengths"
    assert required <= set(ids), f"{run}: {len(required - set(ids))} required questions missing"
    for qid, scores, pred in zip(ids, d["s0"], d["pred"]):
        if qid not in required: continue
        assert len(scores) >= 3 and np.isfinite(scores).all(), f"{run}: invalid scores for {qid}"
        assert isinstance(pred, int) and 0 <= pred < len(scores), f"{run}: invalid answer for {qid}"
    manifest[run] = {"sha256": hashlib.sha256(raw).hexdigest(), "items": len(ids), "required_items": len(required)}
J["validation"] = {"complete": not missing, "missing_runs": missing, "planned_arms": planned, "sources": manifest,
    "intervals": "Entity-cluster bootstrap of seed-mean answers; intervals do not include training-seed uncertainty."}
if args.require_complete and missing:
    raise SystemExit("Incomplete experiment; missing: " + ", ".join(missing))
if args.check_only:
    print(json.dumps(J["validation"], indent=2)); raise SystemExit(0)
if missing: print("INTERIM report; missing: " + ", ".join(missing), file=sys.stderr)
_c = {}
def sc(run):
    if run not in _c:
        p = H + f"out/{run}.json"
        _c[run] = dict(zip(*(lambda d: (d["ids"], d["s0"]))(json.load(open(p))))) if os.path.exists(p) else None
    return _c[run]
def have(runs): return [r for r in runs if sc(r) is not None]
def fc(run, x): return float(int(np.argmax(sc(run)[x["id"]][:2])) == x["gold"])
def cl(x):
    m = x["meta"]
    # Two entities from the same resampling unit must repeat together, not get
    # squared multiplicity just because both endpoints belong to that unit.
    return list(dict.fromkeys([m["cluster"]] + ([m["cluster_b"]] if "cluster_b" in m else [])))
def boot(Q, vals, n=2000):
    """mean of vals (0-100 scale after scaling) with an interval from resampling entity clusters; a question counts with the product of its clusters' multiplicities"""
    if not len(Q): return None
    C = [cl(x) for x in Q]; names = sorted({c for cs in C for c in cs}); ix = {c: i for i, c in enumerate(names)}; K = max(len(c) for c in C); M = np.full((len(Q), K), len(names))
    for r, cs in enumerate(C): M[r, :len(cs)] = [ix[c] for c in cs]
    rng = np.random.default_rng(0); out = []
    for _ in range(n):
        m = np.append(np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)), 1).astype(float); w = m[M].prod(1)
        if w.sum(): out.append(100 * (vals * w).sum() / w.sum())
    return [round(100 * float(vals.mean()), 2), round(float(np.percentile(out, 2.5)), 2), round(float(np.percentile(out, 97.5)), 2)]
def boot_dd(Qa, va, Qb, vb, n=2000):
    """Descriptive difference of differences; IN/OUT have different coverage filters.
    Clusters of both sets are resampled together; this is not a causal estimator.
    """
    Q = Qa + Qb; v = np.concatenate([va, vb]); g = np.array([0] * len(Qa) + [1] * len(Qb)); C = [cl(x) for x in Q]; names = sorted({c for cs in C for c in cs}); ix = {c: i for i, c in enumerate(names)}
    K = max(len(c) for c in C); M = np.full((len(Q), K), len(names))
    for r, cs in enumerate(C): M[r, :len(cs)] = [ix[c] for c in cs]
    rng = np.random.default_rng(0); out = []
    for _ in range(n):
        m = np.append(np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)), 1).astype(float); w = m[M].prod(1)
        if w[g == 0].sum() and w[g == 1].sum(): out.append(100 * ((v * w)[g == 0].sum() / w[g == 0].sum() - (v * w)[g == 1].sum() / w[g == 1].sum()))
    return [round(100 * float(va.mean() - vb.mean()), 2), round(float(np.percentile(out, 2.5)), 2), round(float(np.percentile(out, 97.5)), 2)]
# ---- target rule (entity-blind reference of the one-entity form): the target with the larger typical |effect| among training entities
_t = collections.defaultdict(list)
for p, v in T2.items():
    if v["split"] == "train":
        for c in v["cands"]: _t[(c["fam"], c["target"])].append(abs(c["d"]))
TYP = {k: float(np.median(v)) for k, v in _t.items()}
def rule_ok(x):
    m = x["meta"]; a, b = TYP.get((m["family"], m["a"])), TYP.get((m["family"], m["b"])); return 0.5 if a is None or b is None or a == b else float((0 if a > b else 1) == x["gold"])
XFKEYS = {tuple(r["id"].split("|")[2:]) for r in json.load(open(H + "train/X_F_true.json")) if r["id"].startswith("ukb|xf|")} if os.path.exists(H + "train/X_F_true.json") else set()
XVIDS = {r["qid"] for r in json.load(open(H + "train/X_V_true.json")) if r["id"].startswith("ukb|xv|")} if os.path.exists(H + "train/X_V_true.json") else set()
def facts_cov(x):
    m = x["meta"]; f = m["family"]; cells = [(m["pid"], f, m["target"]), (m["pid_b"], f, m["target"])] if "pid_b" in m else [(m["pid"], f, m["a"]), (m["pid"], f, m["b"])]
    return sum(c in XFKEYS for c in cells)
EXP = {"XV": dict(true=["X_V_true_s0", "X_V_true_s1"], perm=["X_V_perm_s0", "X_V_perm_s1"], matched=["X_V_matched_s0", "X_V_matched_s1"], matched2=["X_V_matched_d2_s0"], ref=["sft_s0", "sft_s1"]),
       "XF": dict(true=["X_F_true_s0", "X_F_true_s1"], perm=["X_F_perm_s0", "X_F_perm_s1"], ref=["sft_plusE", "sft_plusE_s1"])}
J["A"] = {}
for e, arms in EXP.items():
    arms = dict(arms, base=["base"]); A = {a: have(r) for a, r in arms.items()}
    if not A["true"] or not A["perm"]: continue
    J["A"][e] = dict(runs={a: r for a, r in A.items()})
    for st, f in (("ukb_test_within", "one"), ("ukb_test_cross", "two")):
        Q = [x for x in S if x["core"] and x["set"] == st and x["gold"] != 2]
        def ents(x): m = x["meta"]; return [m["pid"]] + ([m["pid_b"]] if "pid_b" in m else [])
        pw = lambda x: fc("base14", x) == 0 and fc("base_q3", x) == 0
        parts = {"IN": [x for x in Q if all(p in IN for p in ents(x))], "OUT": [x for x in Q if all(p in OUTE for p in ents(x))]}
        if e == "XV": parts["IN"] = [x for x in parts["IN"] if x["id"] in XVIDS]                    # the comparisons whose region-D verdict was in training
        if e == "XF": parts["IN2"] = [x for x in parts["IN"] if facts_cov(x) == 2]; parts["IN0"] = [x for x in parts["IN"] if facts_cov(x) == 0]   # both / none of the two facts in training
        o = {}
        for sub, keep in (("all", lambda x: True), ("pw", pw), ("pw3", lambda x: pw(x) and fc("base", x) == 0)):
            V = {}
            for pn, P in parts.items():
                P = [x for x in P if keep(x)]; r = dict(n=len(P), clusters=len({c for x in P for c in cl(x)}))
                if len(P) < 20: o[f"{sub}|{pn}"] = r; continue
                r["rule"] = round(100 * float(np.mean([rule_ok(x) for x in P])), 2) if f == "one" else 50.0
                for a, rs in A.items():
                    if rs:
                        V[(pn, a)] = np.array([np.mean([fc(q, x) for q in rs]) for x in P]); r[a] = boot(P, V[(pn, a)])
                        r[a + "_seeds"] = {q: round(100 * float(np.mean([fc(q, x) for x in P])), 2) for q in rs}
                for a, b in (("true", "perm"), ("true", "matched"), ("true", "matched2"), ("matched2", "matched"), ("true", "ref"), ("perm", "ref"), ("matched", "ref"), ("true", "base")):
                    if (pn, a) in V and (pn, b) in V: r[f"{a}-{b}"] = boot(P, V[(pn, a)] - V[(pn, b)])
                o[f"{sub}|{pn}"] = r; parts_kept = P
            Pi = [x for x in parts["IN"] if keep(x)]; Po = [x for x in parts["OUT"] if keep(x)]
            if ("IN", "true") in V and ("OUT", "true") in V and ("IN", "perm") in V and ("OUT", "perm") in V:
                o[f"{sub}|IN-OUT of true-perm"] = boot_dd(Pi, V[("IN", "true")] - V[("IN", "perm")], Po, V[("OUT", "true")] - V[("OUT", "perm")])
            if ("IN", "true") in V and ("OUT", "true") in V and ("IN", "ref") in V and ("OUT", "ref") in V:
                o[f"{sub}|IN-OUT of true-ref"] = boot_dd(Pi, V[("IN", "true")] - V[("IN", "ref")], Po, V[("OUT", "true")] - V[("OUT", "ref")])
            if ("IN", "matched") in V and ("OUT", "matched") in V:
                o[f"{sub}|IN-OUT of true-matched"] = boot_dd(Pi, V[("IN", "true")] - V[("IN", "matched")], Po, V[("OUT", "true")] - V[("OUT", "matched")])
        J["A"][e][f] = o
# ---------------------------------------------------------------- B effect modification
SUB = [x for x in S if x["set"] == "sub_test" and x["core"]]; DIR = [x for x in SUB if x["gold"] != 2]
RISK = ("people aged 60 or older at baseline", "people with diabetes at baseline", "people with obesity (BMI of 30 or more)", "men", "current smokers")
def opt(u): o = re.findall(r"\n([AB])\. (.*)", u); return o[0][1], o[1][1]
def riskpos(x): return 0 if opt(x["messages"][1]["content"])[0] in RISK else 1
def tgt(i): return i.split("|")[3]
# commonest directional training answer per (family, target, modifier) in terms of the risk group, from every UK Biobank training effect-modification question
sys.path.insert(0, D + "subgroup"); sys.path.insert(0, D + "kgx")
import subenv as SE
TR = collections.defaultdict(collections.Counter); TRM = collections.defaultdict(collections.Counter)
for q in SE.questions("train"):
    if q["gold"] == 2: continue
    u = SE.prompt(q)[1]["content"]; rp = 0 if opt(u)[0] in RISK else 1; hi = int(q["gold"] == rp); p = q["qid"].split("|")
    TR[(p[1], p[2], p[3])][hi] += 1; TRM[(p[1], p[3])][hi] += 1
def blind(x):
    p = x["id"].split("|"); k = (p[2], p[3], p[4]); c = TR.get(k) or TRM.get((p[2], p[4]))
    hi = c.most_common(1)[0][0] if c else 0
    return float((riskpos(x) if hi else 1 - riskpos(x)) == x["gold"])
ARMS = {"base7": ["base"], "base14": ["base14"], "base_q3": ["base_q3"], "noEM": ["div_F_WX", "div_F_WX_r1"], "EM": ["div_F_WXS", "div_F_WXS_s1"], "emSHF": ["div_F_WXS_emSHF_s0", "div_F_WXS_emSHF_s1"], "emEP": ["div_F_WXS_emEP_s0", "div_F_WXS_emEP_s1"], "INV": ["sft_INV"]}
ARMS = {a: have(r) for a, r in ARMS.items()}; G = collections.defaultdict(lambda: collections.defaultdict(list))
for i, x in enumerate(DIR): p = x["id"].split("|"); G[(p[2], p[3], p[4])][int(x["gold"] == riskpos(x))].append(i)
G = {k: [np.array(v[0]), np.array(v[1])] for k, v in G.items() if len(v) == 2}
def balanced(v): return 100 * float(np.sum([min(len(a), len(b)) * (v[a].mean() + v[b].mean()) / 2 for a, b in G.values()]) / np.sum([min(len(a), len(b)) for a, b in G.values()])) if G else None
o = dict(n=len(SUB), n_directional=len(DIR), n_none=len(SUB) - len(DIR), stronger_in_higher_risk_group=round(100 * float(np.mean([x["gold"] == riskpos(x) for x in DIR])), 2),
         all_three_untrained_wrong=round(100 * float(np.mean([fc("base", x) + fc("base14", x) + fc("base_q3", x) == 0 for x in DIR])), 2),
         lower_risk_rule=round(100 * float(np.mean([x["gold"] != riskpos(x) for x in DIR])), 2), blind_rule=boot(DIR, np.array([blind(x) for x in DIR])),
         mixed_groups=len(G), mixed_questions=int(sum(len(a) + len(b) for a, b in G.values())), runs=ARMS)
V = {}
for a, rs in ARMS.items():
    if not rs: continue
    V[a] = np.array([np.mean([fc(r, x) for r in rs]) for x in DIR]); pick = np.array([np.mean([float(int(np.argmax(sc(r)[x["id"]][:2])) == riskpos(x)) for r in rs]) for x in DIR])
    d3 = [json.load(open(H + f"out/{r}.json")) for r in rs]; p3 = [dict(zip(d["ids"], d["pred"])) for d in d3]
    o[a] = dict(forced=boot(DIR, V[a]), picks_higher_risk=round(100 * float(pick.mean()), 2), balanced=balanced(V[a]), three_option=round(100 * float(np.mean([[p[x["id"]] == x["gold"] for x in SUB] for p in p3])), 2),
                says_none=round(100 * float(np.mean([[p[x["id"]] == 2 for x in SUB] for p in p3])), 2), seeds=[round(100 * float(np.mean([fc(r, x) for x in DIR])), 2) for r in rs])
bl = np.array([blind(x) for x in DIR])
for a, b in (("EM", "base7"), ("EM", "noEM"), ("EM", "emSHF"), ("EM", "emEP"), ("emEP", "emSHF"), ("emSHF", "base7")):
    if a in V and b in V: o[f"{a}-{b}"] = boot(DIR, V[a] - V[b])
for a in ("EM", "emEP", "emSHF"):
    if a in V: o[f"{a}-blind_rule"] = boot(DIR, V[a] - bl)
J["B"] = o
report_path = H + "out/exposure_report.json"
with open(report_path + ".tmp", "w") as report_file: json.dump(J, report_file, indent=1)
os.replace(report_path + ".tmp", report_path)
def f(v): return "   n/a" if v is None else f"{v[0]:6.1f} [{v[1]:5.1f},{v[2]:5.1f}]" if isinstance(v, list) else f"{v:6.1f}"
for e in J["A"]:
    print(f"== A {e} runs {J['A'][e]['runs']}")
    for form in ("one", "two"):
        for k, r in J["A"][e][form].items():
            if isinstance(r, list): print(f"   {form} {k:28s} {f(r)}"); continue
            print(f"   {form} {k:10s} n {r['n']:4d} cl {r['clusters']:2d} rule {f(r.get('rule'))} | " + " ".join(f"{a} {f(r.get(a))}" for a in ("base", "ref", "perm", "matched", "matched2", "true") if a in r) + " | " + " ".join(f"{a} {f(r[a])}" for a in ("true-perm", "true-matched", "true-matched2", "true-ref") if a in r))
print("== B", {k: v for k, v in o.items() if not isinstance(v, dict) and not isinstance(v, list)}, "blind rule", f(o["blind_rule"]))
for a in ARMS:
    if a in o: print(f"   {a:8s} forced {f(o[a]['forced'])} seeds {o[a]['seeds']} picks higher-risk {o[a]['picks_higher_risk']:5.1f} balanced {f(o[a]['balanced'])} three-option {o[a]['three_option']:5.1f} says none {o[a]['says_none']:5.1f}")
for k in o:
    if "-" in k and isinstance(o[k], list): print(f"   {k:18s} {f(o[k])}")
