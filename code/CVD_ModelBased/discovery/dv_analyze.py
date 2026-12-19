#!/usr/bin/env python3
"""Replication-verified discovery — experimenter-side analysis of finished runs on one split (never fed back to a proposer).

Usage: python dv_analyze.py <split> <tag> name=rows.json [name=rows.json ...]   (the first run is the reference)
For every run: the summary, the same claims with plug-in probabilities (`name+plugin`), the reward split by the fate of the claim and by problem kind,
and the model-free baselines on the same problems (random, scan_top; eig when the pool priors cover the split). Writes out/analysis/<tag>.json."""
import sys, os, json, copy
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dv_env as E, dv_spec as S, dv_score as SC, dv_baseline as B, dv_prior_base as PB
SPLIT, TAG = sys.argv[1], sys.argv[2]; ARMS = [a.split("=", 1) for a in sys.argv[3:]]; PRIORS = os.environ.get("DV_PRIORS", "q27").split(","); PIDS = E.PIDS[SPLIT]; D = E.OUT + "analysis/"; os.makedirs(D, exist_ok=True); os.chmod(D, 0o700)
def plug(rows):
    out = copy.deepcopy(rows)
    for r in out:
        for c in r["claims"]:
            if c["status"] == "ok": c["p"] = S.plug_in(c["d"], c["se"], S.scale_of(c["claim"]))
    return out
RUNS = {}
for name, path in ARMS:
    rows = [r for r in json.load(open(path)) if r["pid"] in set(PIDS)]; RUNS[name] = rows; RUNS[name + "+plugin"] = plug(rows)
pool = [x for x in json.load(open(E.OUT + "baseline/pool_s0.json")) if x["pid"] in set(PIDS)]
RUNS["random"] = B.as_rows(pool, lambda c: c[:E.KMAX]); RUNS["scan_top"] = B.as_rows(pool, lambda c: sorted(c, key=lambda r: -abs(r["d"] / r["se"]))[:E.KMAX])
have = SC._load(E.OUT + "prior/q27.canon.jsonl")
def pdec(c):
    m = S.MARGIN[S.scale_of(c["claim"])]; sh = S.KAPPA * c["se"]; tau = (c["se"] ** 2 + sh ** 2) ** 0.5; thr = max(m, S.ZMIN * sh); c0 = m - 1.96 * sh
    return (1 - S.ncdf((thr - c["d"]) / tau)) + S.ncdf((-thr - c["d"]) / tau) + ((S.ncdf((c0 - c["d"]) / tau) - S.ncdf((-c0 - c["d"]) / tau)) if c0 > 0 else 0)
RUNS["scan_decided"] = B.as_rows(pool, lambda cl: sorted(cl, key=lambda c: -pdec(c))[:E.KMAX])      # the 6 claims most likely to be decided (directional or null), no prior needed
def pdir(c):
    """probability, from region D alone, that the held-out regions conclude a direction for this claim (the larger of the two directional masses of the plug-in rule)."""
    m = S.MARGIN[S.scale_of(c["claim"])]; sh = S.KAPPA * c["se"]; tau = (c["se"] ** 2 + sh ** 2) ** 0.5; thr = max(m, S.ZMIN * sh)
    return max(1 - S.ncdf((thr - c["d"]) / tau), S.ncdf((-thr - c["d"]) / tau))
RUNS["scan_dir"] = B.as_rows(pool, lambda cl: sorted(cl, key=lambda c: -pdir(c))[:E.KMAX])          # the 6 claims most likely to be confirmed as directional: the model-free counterpart of the 'donly' objective
# a scan with a larger budget: every random pool drawn so far (pool_s0, pool_s1, ...) merged per problem
import glob
merged = {}
for f in sorted(glob.glob(E.OUT + "baseline/pool_s?.json")):
    for x in json.load(open(f)):
        if x["pid"] in set(PIDS):
            for c in x["claims"]: merged.setdefault(x["pid"], {}).setdefault(c["family"], c)
NPOOL = len(glob.glob(E.OUT + "baseline/pool_s?.json")); pool2 = [dict(pid=p, claims=list(merged[p].values())) for p in PIDS if p in merged]
if NPOOL > 1:
    k = 30 * NPOOL; print("merged pools:", NPOOL, "| candidates per problem:", round(float(np.mean([len(x["claims"]) for x in pool2])), 1), flush=True)
    RUNS[f"scan_top{k}"] = B.as_rows(pool2, lambda cl: sorted(cl, key=lambda c: -abs(c["d"] / c["se"]))[:E.KMAX])
    RUNS[f"scan_dir{k}"] = B.as_rows(pool2, lambda cl: sorted(cl, key=lambda c: -pdir(c))[:E.KMAX])
if all(c["family"] in have for x in pool for c in x["claims"]):
    RUNS["eig"] = B.as_rows(pool, lambda cl: sorted(cl, key=lambda c: -pdec(c) * sum((a - b) ** 2 for a, b in zip(c["p"], SC.orient(have[c["family"]], SC.canon(c["claim"])[1]))))[:E.KMAX])
ALL = {}
for rows in RUNS.values(): ALL.update(SC.ok_claims(rows))
V = SC.judge(ALL, f"an_{TAG}", workers=12); OUT = {}
for pm in PRIORS:
    PI = PB.prior(ALL) if pm == "base" else SC.prior(ALL if pm.split("+")[0] in E.L.PORT else {f: c for f, c in ALL.items() if V.get(f) in (0, 1, 2)}, pm, workers=int(os.environ.get("DV_WORKERS", 4))); res, PP, split = {}, {}, {}
    for name, rows in RUNS.items():
        sc = SC.score(rows, V, PI); P = SC.per_p(rows, sc); PP[name] = P; res[name] = SC.summ(P); nrun = len(rows) or 1; ok = sc[sc.status == "ok"] if len(sc) else sc
        fate = lambda x: "void" if x.status != "ok" else "undecided" if not x.det else "direction confirmed, prior wrong" if x.beyond else "direction confirmed, prior right" if x.disc else "direction refuted" if x["false"] else "null confirmed" if x.null_ok else "null refuted"
        sc["fate"] = sc.apply(fate, axis=1); sc["kind"] = sc.pid.map(lambda p: E.PROB[p]["kind"])
        g = sc.groupby("fate"); split[name] = dict(by_fate={k: dict(claims_per_problem=round(len(v) / nrun, 3), reward_per_problem=round(v.r.sum() / nrun, 3), reward_per_claim=round(v.r.mean(), 3)) for k, v in g},
                                                   by_kind={k: dict(reward=round(v.reward.mean(), 3), disc=round(v.disc.mean(), 2), beyond=round(v.beyond.mean(), 2), false=round(v["false"].mean(), 2), null_ok=round(v.null_ok.mean(), 2)) for k, v in P.groupby(P.index.map(lambda p: E.PROB[p]["kind"]))},
                                                   null_prior_none=round(float(np.mean([PI[f][2] for f in sc[sc.null_ok].family if f in PI])), 3) if sc.null_ok.any() else None)
        if pm == PRIORS[0]: E.save(json.loads(sc.to_json(orient="records")), D + f"{TAG}_claims_{name}.json")
    ref = ARMS[0][0]; cmp = {name: SC.compare(P, PP[ref]) for name, P in PP.items() if name != ref}
    cmp2 = {name: SC.compare(P, PP["scan_top"]) for name, P in PP.items() if name != "scan_top"}      # against the model-free scan on the same problems
    OUT[pm] = dict(summary=res, split=split, vs_reference=cmp, vs_scan_top=cmp2, covered=len(PI), claims=len(ALL))
    print(f"\n===== split {SPLIT}, prior {pm} ({len(PI)}/{len(ALL)} claims) =====")
    print(pd.DataFrame(res).T[["problems", "reward", "reward_np", "claims", "valid", "decided", "discoveries", "beyond_prior", "false", "undecided_directional", "null_confirmed", "fdr_pct", "tokens", "data_queries"]].to_string())
    print("\n-- difference from", ref, "(95% paired cluster bootstrap)")
    print(pd.DataFrame({k: {m: f"{v[m]['d']:+.3f} [{v[m]['lo95']:+.3f}, {v[m]['hi95']:+.3f}]" for m in ("reward", "reward_np", "disc", "beyond", "false")} for k, v in cmp.items()}).T.to_string())
    print("\n-- difference from scan_top (95% paired cluster bootstrap)")
    print(pd.DataFrame({k: {m: f"{v[m]['d']:+.3f} [{v[m]['lo95']:+.3f}, {v[m]['hi95']:+.3f}]" for m in ("reward", "reward_np", "disc", "beyond", "false")} for k, v in cmp2.items()}).T.to_string())
    for name in RUNS:
        if name.endswith("+plugin"): continue
        print(f"\n-- {name}: reward by fate of the claim (per problem)"); print(pd.DataFrame(split[name]["by_fate"]).T.to_string()); print("   by kind:", split[name]["by_kind"], "| mean prior P(none) on confirmed nulls:", split[name]["null_prior_none"])
E.save(dict(split=SPLIT, arms=dict(ARMS), priors=OUT), D + f"{TAG}.json")
