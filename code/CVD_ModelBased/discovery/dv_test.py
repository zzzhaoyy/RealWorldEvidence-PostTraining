#!/usr/bin/env python3
"""Replication-verified discovery — evaluation on held-out PROBLEMS (entities never used in training or validation), after the loops have finished.

Usage: python dv_test.py <split=test> <reps=2> <name>=<harness.json> [<name>=<harness.json> ...]   (the first harness is the reference for paired comparisons)
Writes out/test/<split>/rows_<name>.json (executor runs, cached), claims_<name>.json (per-claim records) and summary.json.
For every harness: the executor's own probabilities, and the same claims with the plug-in probabilities (dv_spec.plug_in) — the second separates WHICH claims were chosen from HOW WELL their probabilities were set.
Baselines without a language model (dv_baseline.py: random, scan_top) and, when out/prior/<model>.jsonl covers the pool, `eig` (30 random claims, the 6 with the largest expected reward) are scored on the same problems.
Priors: DV_PRIORS (default "q27"; also "opus" and "base" = dv_prior_base, verdict frequencies of random claims of the same shape on the training problems); the first one is the prior the loops were trained against."""
import sys, os, json, copy
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dv_env as E, dv_spec as S, dv_score as SC, dv_prior_base as PB
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"; REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 2; ARMS = [a.split("=", 1) for a in sys.argv[3:]]; PRIORS = os.environ.get("DV_PRIORS", "q27").split(","); W = int(os.environ.get("DV_WORKERS", 8))
D = E.OUT + f"test/{SPLIT}/"; os.makedirs(D, exist_ok=True); os.chmod(E.OUT + "test", 0o700); os.chmod(D, 0o700); PIDS = E.PIDS[SPLIT]; RUNS = {}
def plug(rows):
    out = copy.deepcopy(rows)
    for r in out:
        for c in r["claims"]:
            if c["status"] == "ok": c["p"] = S.plug_in(c["d"], c["se"], S.scale_of(c["claim"]))
    return out
for name, path in ARMS:
    f = D + f"rows_{name}.json"
    if os.path.exists(f): rows = json.load(open(f))
    else: h = json.load(open(path)); rows = E.run(h, PIDS, "q27", REPS, W, label=name); E.save(rows, f)
    RUNS[name] = rows; RUNS[name + "+plugin"] = plug(rows)
seed = 0; bf = E.OUT + f"baseline/pool_s{seed}.json"
if os.path.exists(bf):
    import dv_baseline as B
    pool = [x for x in json.load(open(bf)) if x["pid"] in set(PIDS)]
    RUNS["random"] = B.as_rows(pool, lambda c: c[:E.KMAX]); RUNS["scan_top"] = B.as_rows(pool, lambda c: sorted(c, key=lambda r: -abs(r["d"] / r["se"]))[:E.KMAX])
    have = SC._load(E.OUT + "prior/q27.canon.jsonl")
    if all(c["family"] in have for x in pool for c in x["claims"]):
        def eig(cl):
            """expected reward of a claim if the held-out verdict follows the plug-in probabilities: P(decided) * |p - prior|^2 (the expected Brier gain of p over the prior when the truth is drawn from p)."""
            def val(c):
                m = S.MARGIN[S.scale_of(c["claim"])]; sh = S.KAPPA * c["se"]; tau = (c["se"] ** 2 + sh ** 2) ** 0.5; thr = max(m, S.ZMIN * sh); c0 = m - 1.96 * sh
                pdec = (1 - S.ncdf((thr - c["d"]) / tau)) + S.ncdf((-thr - c["d"]) / tau) + ((S.ncdf((c0 - c["d"]) / tau) - S.ncdf((-c0 - c["d"]) / tau)) if c0 > 0 else 0)
                return pdec * sum((a - b) ** 2 for a, b in zip(c["p"], SC.orient(have[c["family"]], SC.canon(c["claim"])[1])))
            return sorted(cl, key=lambda c: -val(c))[:E.KMAX]
        RUNS["eig"] = B.as_rows(pool, eig)
# one judge call and one prior call per prior model for everything
ALL = {}
for rows in RUNS.values(): ALL.update(SC.ok_claims(rows))
V = SC.judge(ALL, f"test_{SPLIT}", workers=16); OUTS = {}
for pm in PRIORS:
    PI = PB.prior(ALL) if pm == "base" else SC.prior(ALL if pm.split("+")[0] in E.L.PORT else {f: c for f, c in ALL.items() if V.get(f) in (0, 1, 2)}, pm, workers=8 if pm.split("+")[0] in E.L.PORT else 5); res = {}; PP = {}      # a prior from the Claude CLI is asked only for claims the held-out regions decide: the others earn 0 whatever the prior says
    for name, rows in RUNS.items():
        sc = SC.score(rows, V, PI); P = SC.per_p(rows, sc); PP[name] = P; res[name] = SC.summ(P)
        if pm == PRIORS[0]: E.save(json.loads(sc.to_json(orient="records")), D + f"claims_{name}.json")
    ref = ARMS[0][0] if ARMS else "random"
    cmp = {name: SC.compare(P, PP[ref]) for name, P in PP.items() if name != ref}
    OUTS[pm] = dict(summary=res, vs_reference=cmp, reference=ref, covered=len(PI), claims=len(ALL))
    print(f"\n===== prior {pm} ({len(PI)}/{len(ALL)} claims) =====")
    print(pd.DataFrame(res).T[["problems", "reward", "reward_np", "claims", "valid", "decided", "discoveries", "beyond_prior", "false", "fdr_pct", "null_confirmed", "tokens", "data_queries"]].to_string())
    print(pd.DataFrame({k: {m: f"{v[m]['d']:+.3f} [{v[m]['lo95']:+.3f}, {v[m]['hi95']:+.3f}]" for m in ("reward", "disc", "beyond", "false")} for k, v in cmp.items()}).T.to_string())
E.save(dict(split=SPLIT, reps=REPS, problems=len(PIDS), clusters=len({E.CLUSTER[p] for p in PIDS}), arms=dict(ARMS), priors=OUTS), D + "summary.json")
