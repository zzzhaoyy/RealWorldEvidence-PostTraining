#!/usr/bin/env python3
"""Does the untrained model already order diseases by severity when asked in plain words, and is that the ordering the trained model uses on the
cohort's two-disease questions about diseases it never saw in training? (2026-12-14, development analysis; needs out/g_prior_base.json from d10_eval.py
on suite_gprior.json, see g46_prior_suite.py)
PLAIN RULE on a cohort question 'which of Y1, Y2 has the stronger effect on target t': the condition the untrained model calls the more serious one in
plain words (wording 'death' or 'health'). It uses no cohort number at all.
Reported: Spearman of the plain ranking (share of the 90 other conditions a condition is called more serious than) with the cohort's severity; accuracy of
the plain rule against the untrained model's own answer to the cohort question and the oracle severity rule; agreement of trained models with the plain
rule and where their gain sits. Intervals: entity clusters resampled. Usage: python g47_prior_report.py -> out/g_prior_report.json"""
import json, os, collections, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; T2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json")); kind = {p: v["kind"] for p, v in T2.items()}; split = {p: v["split"] for p, v in T2.items()}
cell = {p: {(c["fam"], c["target"]): c["d"] for c in v["cands"]} for p, v in T2.items()}; FAM = {"C2D", "C2B", "B2C", "R2B", "G2B", "G2D", "G2C"}; rng = np.random.default_rng(0)
def sev(e, f="C2D", t=None):
    v = [abs(d) for (ff, tt), d in cell[e].items() if ff == f and tt != t]; return float(np.mean(v)) if v else np.nan
def spear(u, v): return float(np.corrcoef(np.argsort(np.argsort(u)), np.argsort(np.argsort(v)))[0, 1])
d = json.load(open(H + "out/g_prior_base.json")); WIN = {}                         # (wording, p, q) -> 1 if p is called the more serious one
for id_, s0 in zip(d["ids"], d["s0"]):
    _, w, p, q = id_.split("|"); v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); a_ = int(v[:2].argmax()); WIN[(w, p, q)] = a_ == 0; WIN[(w, q, p)] = a_ == 1
CO = sorted({k[1] for k in WIN}); R = dict(conditions=len(CO), ranking={}); SEV = {p: sev(p) for p in CO}; DTH = {p: abs(cell[p].get(("C2D", "death"), np.nan)) for p in CO}
for w in ("death", "health"):
    share = {p: float(np.mean([WIN[(w, p, q)] for q in CO if q != p])) for p in CO}; o = {}
    for lab, P in (("all", CO), ("training", [p for p in CO if split[p] == "train"]), ("unseen test", [p for p in CO if split[p] == "test"]), ("unseen validation", [p for p in CO if split[p] == "val"])):
        u = np.array([share[p] for p in P]); v = np.array([SEV[p] for p in P]); bs = [spear(u[ix], v[ix]) for ix in (rng.integers(0, len(P), len(P)) for _ in range(2000)) if len(set(ix)) > 3]
        dd = np.array([DTH[p] for p in P]); ok = ~np.isnan(dd); o[lab] = dict(n=len(P), with_cohort_severity=[round(spear(u, v), 2), round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)], with_cohort_death_rate_ratio=round(spear(u[ok], dd[ok]), 2))
    R["ranking"][w] = dict(o); SHARE = globals().setdefault("SHARE", {}); SHARE[w] = share; print(f"plain ranking [{w}] vs cohort severity: " + " | ".join(f"{k} (n {v['n']}) {v['with_cohort_severity']}, vs death {v['with_cohort_death_rate_ratio']}" for k, v in o.items()), flush=True)
    top = sorted(CO, key=lambda p: -share[p]); print(f"   called most serious: {[T2[p]['entity'] for p in top[:6]]} | least: {[T2[p]['entity'] for p in top[-6:]]}")
top = sorted(CO, key=lambda p: -SEV[p]); print(f"   cohort severity, largest: {[T2[p]['entity'] for p in top[:6]]} | smallest: {[T2[p]['entity'] for p in top[-6:]]}")
for suite, fn, MODELS in (("test", "suite_gtest.json", [("untrained", ["g_test_base"]), ("300 answers", [f"g_BAL_s{s}_r1_test" for s in (0, 1)]), ("1,200 answers", [f"g_BAL_s{s}_r4_test" for s in (0, 1)]), ("control: 1,200, answers permuted keeping the options", ["g_DEFPERM_s0_r4_test"])]),
                          ("conf", "suite_gconf.json", [("untrained", ["gr_BASE_test"]), ("300 answers", [f"gc_BAL_s{s}_r1_test" for s in (2, 3, 4)]), ("1,200 answers", [f"gc_BAL_s{s}_r4_test" for s in (2, 3, 4)]), ("all 14,439 answers", [f"gr_FULL_s{s}_test" for s in (2, 3, 4)]),
                                                        ("control: 300, answers permuted inside type", [f"gd_PERM1{h}_s{s}_test" for h in "AB" for s in (5, 6, 7)])])):
    T = json.load(open(H + fn)); ID = {x["id"]: i for i, x in enumerate(T)}
    def parse(x):
        tk = x["id"].split("|"); i = [j for j, t in enumerate(tk) if t in FAM][-1]; return tk[i], tk[i + 1], tk[i + 2:i + 4], x["meta"]["type"].split("|")[1]
    Q = [i for i, x in enumerate(T) if x["meta"]["type"].startswith("col|") and x["gold"] != 2 and all(e in SEV for e in parse(x)[2]) and not any(np.isnan(sev(e, parse(x)[0], parse(x)[1])) for e in parse(x)[2])]
    gold = np.array([T[i]["gold"] for i in Q]); P = [parse(T[i]) for i in Q]; fam = np.array([p[0] for p in P]); flip = lambda p, pol: p if pol == "str" else 1 - p
    own = np.array([flip(int(sev(e[1], f, t) > sev(e[0], f, t)), pol) for f, t, e, pol in P]); PL = {w: np.array([flip(int(WIN[(w, e[1], e[0])]), pol) for f, t, e, pol in P]) for w in ("death", "health")}
    cl = sorted({c for i in Q for c in (T[i]["meta"]["cluster"], T[i]["meta"].get("cluster_b") or T[i]["meta"]["cluster"])}); cx = {c: j for j, c in enumerate(cl)}
    c1 = np.array([cx[T[i]["meta"]["cluster"]] for i in Q]); c2 = np.array([cx[T[i]["meta"].get("cluster_b") or T[i]["meta"]["cluster"]] for i in Q])
    W = [(lambda b: b[c1] * np.where(c2 != c1, b[c2], 1.0))(np.bincount(rng.integers(0, len(cl), len(cl)), minlength=len(cl)).astype(float)) for _ in range(1000)]
    def est(v, m=None, v2=None):
        m = np.ones(len(Q), bool) if m is None else m; g = lambda u, w: 100 * float((w[m] * u[m]).sum() / w[m].sum()) if w[m].sum() > 0 else np.nan; f = (lambda w: g(v, w)) if v2 is None else (lambda w: g(v, w) - g(v2, w))
        b = np.array([f(w) for w in W]); b = b[~np.isnan(b)]; return [round(f(np.ones(len(Q))), 1), round(float(np.percentile(b, 2.5)), 1), round(float(np.percentile(b, 97.5)), 1)]
    C = {}
    for lab, files in MODELS:
        c_ = []
        for f_ in files:
            if not os.path.exists(H + f"out/{f_}.json"): continue
            dd = json.load(open(H + f"out/{f_}.json")); ch = {}
            for id_, s0 in zip(dd["ids"], dd["s0"]): v = np.array(s0[:3]) + np.array(dd["s1"][id_][:3]); ch[ID[id_]] = int(v[:2].argmax())
            c_.append(np.array([ch[i] for i in Q]))
        if c_: C[lab] = c_
    base = np.mean([(c == gold) for c in C["untrained"]], 0); o = dict(questions=len(Q), clusters=len(cl), own_severity_rule=est((own == gold).astype(float)), untrained_on_the_cohort_question=est(base), plain={}, models={})
    print(f"[{suite}] {len(Q)} two-disease questions about unseen conditions | oracle own severity {o['own_severity_rule']} | untrained model on the cohort question {o['untrained_on_the_cohort_question']}")
    for w in PL:
        pr = PL[w]; right = pr == gold; o["plain"][w] = dict(rule=est(right.astype(float)), rule_minus_untrained_cohort_answer=est(right.astype(float), None, base), agrees_with_own_severity=est((pr == own).astype(float)),
            by_family={f: [round(100 * float(right[fam == f].mean()), 1), int((fam == f).sum())] for f in sorted(set(fam))}, models={})
        print(f"  plain rule [{w}]: accuracy {o['plain'][w]['rule']} | minus the untrained model's cohort answer {o['plain'][w]['rule_minus_untrained_cohort_answer']} | agrees with own severity {o['plain'][w]['agrees_with_own_severity']} | by family {o['plain'][w]['by_family']}")
        for lab, c_ in C.items():
            a_ = np.mean([(c == gold) for c in c_], 0); g_ = np.mean([(c == pr) for c in c_], 0)
            o["plain"][w]["models"][lab] = m = dict(accuracy=est(a_), agrees_with_plain=est(g_), plain_right=est(a_, right), plain_wrong=est(a_, ~right), gain_plain_right=est(a_, right, base), gain_plain_wrong=est(a_, ~right, base))
            print(f"      {lab:52s} accuracy {m['accuracy'][0]:5.1f} | agrees with plain rule {m['agrees_with_plain']} | plain right {m['plain_right'][0]:5.1f} (gain {m['gain_plain_right']}) | plain wrong {m['plain_wrong'][0]:5.1f} (gain {m['gain_plain_wrong']})")
    R["rule_" + suite] = o
json.dump(R, open(H + "out/g_prior_report.json", "w"), indent=1)
