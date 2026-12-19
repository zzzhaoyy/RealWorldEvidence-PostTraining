#!/usr/bin/env python3
"""xp30 (exploratory, 2026-12-17): two-entity questions ('which of two UNSEEN entities has the stronger effect on target t'). No training answer names either entity.
LEVEL of an entity in a family = mean |effect| over the family's targets other than the asked one (one number per entity, from the cohort table).
A  accuracy against the gap between the two levels (untrained, full-pool training gv_V14439, permuted control)
B  the model's implied level of every unseen entity (share of its two-entity questions on which the model calls it the stronger one) against the cohort's share
C  per entity: accuracy after training against (i) how far its level lies from the other entities', (ii) what the untrained model says in plain words (g_prior_base)
Aggregates only. Usage: python xp30_two_entity.py -> out/xp_two_entity.json"""
import sys, json, collections, numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, __file__.rsplit("/", 1)[0]); import xp_common as X
T2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json")); name = {p: v["entity"] for p, v in T2.items()}; kind = {p: v["kind"] for p, v in T2.items()}
cell = {p: {(c["fam"], c["target"]): abs(c["d"]) for c in v["cands"]} for p, v in T2.items()}
def level(p, fam, t):
    v = [d for (f, tt), d in cell[p].items() if f == fam and tt != t]; return float(np.mean(v)) if v else None
# plain-language prior of the untrained model: share of pairs in which it names the condition as the more serious one (both wordings pooled)
PS = X.load_suite("suite_gprior.json"); pc, _, pm = X.scores("g_prior_base", PS); pw = collections.defaultdict(list)
for x, c in zip(PS, pc): pw[x["meta"]["pid"]].append(float(c == 0)); pw[x["meta"]["pid_b"]].append(float(c == 1))
PRIOR = {p: float(np.mean(v)) for p, v in pw.items()}
OUT = {}
for u, sf, base, suf in (("val", "suite_gconf.json", "gr_BASE_test", "conf"), ("test", "suite_gtest.json", "g_test_base", "dev")):
    S = X.load_suite(sf); I = [i for i, x in enumerate(S) if x["meta"]["type"].startswith("col|") and x["gold"] != 2]; gold = np.array([S[i]["gold"] for i in I])
    runs = {"untrained": [base], "trained": [f"gv_V14439_s{s}_{suf}" for s in (20, 21, 22, 23, 24)], "permuted": [f"gv_P14439_s{s}_{suf}" for s in (20, 21, 22)]}
    CH = {k: np.array([X.scores(n, S)[0][I] for n in v]) for k, v in runs.items()}; ACC = {k: (v == gold).mean(0) for k, v in CH.items()}
    fam = [S[i]["meta"]["type"].split("|")[2] for i in I]; pol = [S[i]["meta"]["type"].split("|")[1] for i in I]; tg = [S[i]["id"].split("|")[5] for i in I]; e1 = [S[i]["meta"]["pid"] for i in I]; e2 = [S[i]["meta"]["pid_b"] for i in I]
    # which option is the truly STRONGER entity (gold is the weaker one in 'wk' questions)
    strong = np.array([g if p == "str" else 1 - g for g, p in zip(gold, pol)]); l1 = np.array([level(a, f, t) or np.nan for a, f, t in zip(e1, fam, tg)]); l2 = np.array([level(b, f, t) or np.nan for b, f, t in zip(e2, fam, tg)])
    gap = np.where(strong == 0, l1 - l2, l2 - l1); ok = ~np.isnan(gap); kd = np.array([kind[a] for a in e1]); res = {"questions": len(I)}
    print(f"\n== {u}: {len(I)} directional two-entity questions; level rule right {100*(gap[ok]>0).mean():.1f}%")
    for k in ("cond", "drug", "gene"):
        m = kd == k
        if m.sum(): print(f"   kind {k:5s} n {m.sum():5d}: untrained {100*ACC['untrained'][m].mean():5.1f}  trained {100*ACC['trained'][m].mean():5.1f}  permuted {100*ACC['permuted'][m].mean():5.1f}  level rule {100*(gap[m&ok]>0).mean():5.1f}")
    # A: accuracy by signed level gap (quintiles of |gap| among level-right, and level-wrong apart), conditions only
    m = ok & (kd == "cond"); q = np.quantile(np.abs(gap[m]), [0, .2, .4, .6, .8, 1]); A = []
    for lab, sel in [("level points the wrong way", m & (gap <= 0))] + [(f"level right, gap quintile {j+1}", m & (gap > 0) & (np.abs(gap) >= q[j]) & (np.abs(gap) <= q[j + 1])) for j in range(5)]:
        A.append(dict(group=lab, n=int(sel.sum()), untrained=round(100 * ACC["untrained"][sel].mean(), 1), trained=round(100 * ACC["trained"][sel].mean(), 1), permuted=round(100 * ACC["permuted"][sel].mean(), 1))); print("   A", A[-1])
    res["A"] = A
    # B: implied level per entity
    said = lambda k: np.where(np.array(pol) == "str", CH[k], 1 - CH[k])          # option the model calls the stronger one, per run
    E = sorted(set(e1) | set(e2)); rows = []
    for e in E:
        m1 = np.array([a == e for a in e1]); m2 = np.array([b == e for b in e2]); n = int(m1.sum() + m2.sum())
        if n < 20: continue
        f = lambda arr: float((np.concatenate([(arr[..., m1] == 0).ravel(), (arr[..., m2] == 1).ravel()])).mean())
        rows.append(dict(entity=e, kind=kind[e], n=n, cohort=f(strong[None]), untrained=f(said("untrained")), trained=f(said("trained")), permuted=f(said("permuted")), prior=PRIOR.get(e),
                         acc_untrained=float(np.concatenate([ACC["untrained"][m1], ACC["untrained"][m2]]).mean()), acc_trained=float(np.concatenate([ACC["trained"][m1], ACC["trained"][m2]]).mean())))
    for k in ("cond", "drug", "gene"):
        R = [r for r in rows if r["kind"] == k]
        if len(R) < 5: continue
        co = np.array([r["cohort"] for r in R]); sp = {c: round(float(spearmanr(co, [r[c] for r in R])[0]), 2) for c in ("untrained", "trained", "permuted")}
        if k == "cond": sp["plain-language prior"] = round(float(spearmanr(co, [r["prior"] for r in R])[0]), 2); sp["trained vs plain prior"] = round(float(spearmanr([r["trained"] for r in R], [r["prior"] for r in R])[0]), 2)
        ext = np.abs(co - 0.5); sp["accuracy after training vs extremeness of the cohort level"] = round(float(spearmanr(ext, [r["acc_trained"] for r in R])[0]), 2); sp["accuracy untrained vs extremeness"] = round(float(spearmanr(ext, [r["acc_untrained"] for r in R])[0]), 2)
        sp["gain vs error of the untrained level"] = round(float(spearmanr(np.abs(np.array([r["untrained"] for r in R]) - co), [r["acc_trained"] - r["acc_untrained"] for r in R])[0]), 2)
        sp["remaining error after training vs error of the plain prior"] = round(float(spearmanr(np.abs(np.array([r["trained"] for r in R]) - co), np.abs(np.array([r["prior"] for r in R]) - co))[0]), 2) if k == "cond" else None
        res[f"B_{k}"] = dict(entities=len(R), spearman_with_cohort_level=sp); print(f"   B {k}: {len(R)} entities, Spearman with the cohort's level:", sp)
    for r in sorted([r for r in rows if r["kind"] == "cond"], key=lambda r: r["cohort"]):
        print(f"      {r['entity'][:30]:30s} n {r['n']:4d} cohort {r['cohort']:.2f} | untrained {r['untrained']:.2f} trained {r['trained']:.2f} plain prior {r['prior']:.2f} | accuracy {100*r['acc_untrained']:5.1f} -> {100*r['acc_trained']:5.1f}")
    res["entities"] = rows; OUT[u] = res
json.dump(OUT, open(X.H + "out/xp_two_entity.json", "w"), indent=1)
