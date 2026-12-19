#!/usr/bin/env python3
"""Confirmatory analysis of the acquisition experiment, exactly as pre-registered in out/g_conf_prereg.json (g12_prereg.py; audit R06 / N6, 2026-12-12).
Reads out/gc_<arm>_s<seed>_r<round>_test.json (d10_eval on suite_gconf.json, validation entities). Refuses to print any score until the whole grid exists
(`--status` lists what is missing and prints no score).
Score of a run: forced choice between the two directions (scores of both option orders added) on directional questions, macro over the scored types, mean
over rounds 1-4. Arm = mean over seeds. Draws: validation clusters resampled (question weight = product of the multiplicities of its distinct clusters) and,
in the same draw, the training seeds of each arm resampled. Two-sided p = 2 min(P(d <= 0), P(d >= 0)), Holm over the primary comparisons.
Usage: python g32_conf_report.py [--status] -> out/g_conf_report.json / .txt"""
import json, os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; PR = json.load(open(H + "out/g_conf_prereg.json")); G = PR["grid"]; ARMS, SEEDS, ROUNDS = G["arms"], G["seeds"], G["rounds"]
need = [f"gc_{a}_s{s}_r{r}_test" for a in ARMS for s in SEEDS for r in range(1, ROUNDS + 1)]; miss = [n for n in need if not os.path.exists(H + f"out/{n}.json")]
if miss or "--status" in sys.argv:
    print(f"grid: {len(need) - len(miss)} of {len(need)} evaluations exist; missing {len(miss)}" + (f", e.g. {miss[:4]}" if miss else "")); print("no score is reported until the grid is complete"); sys.exit(0)
S = json.load(open(H + "suite_gconf.json")); CT = json.load(open(H + "out/g_conf_types.json")); TYPES = CT["scored_types"]; ID = {x["id"]: i for i, x in enumerate(S)}; N = len(S)
gold = np.array([x["gold"] for x in S]); tix = {t: k for k, t in enumerate(TYPES)}; typ = np.array([tix.get(x["meta"]["type"], -1) for x in S]); dirm = (gold != 2) & (typ >= 0)
CL = [x["meta"]["clusters"] for x in S]; names = sorted({c for cs in CL for c in cs}); cx = {c: i for i, c in enumerate(names)}; C = len(names)
c1 = np.array([cx[cs[0]] for cs in CL]); c2 = np.array([cx[cs[1]] if len(cs) == 2 else -1 for cs in CL])
def load(name):
    d = json.load(open(H + f"out/{name}.json")); fc = np.zeros(N); th = np.zeros(N); seen = np.zeros(N, bool)
    for id_, s0 in zip(d["ids"], d["s0"]):
        i = ID[id_]; v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); fc[i] = float(int(v[:2].argmax()) == gold[i]); th[i] = float(int(v.argmax()) == gold[i]); seen[i] = True
    assert seen.all(), name; return fc, th
TM = np.stack([(typ == k) & dirm for k in range(len(TYPES))]).astype(float)          # types x questions (directional)
TA = np.stack([typ == k for k in range(len(TYPES))]).astype(float)
def macro(c, w, M=TM): return 100 * float(np.mean((M * w) @ c / np.maximum((M * w).sum(1), 1e-12)))
def per_type(c, M=TM): return {t: round(100 * float((M[k] @ c) / M[k].sum()), 1) for k, t in enumerate(TYPES)}
FC = {(a, s): [load(f"gc_{a}_s{s}_r{r}_test") for r in range(1, ROUNDS + 1)] for a in ARMS for s in SEEDS}
rng = np.random.default_rng(0); NB = 2000; ONE = np.ones(N)
def wdraw(): b = np.bincount(rng.integers(0, C, C), minlength=C).astype(float); return b[c1] * np.where(c2 >= 0, b[np.maximum(c2, 0)], 1.0)
W = [wdraw() for _ in range(NB)]; SD = {a: rng.integers(0, len(SEEDS), (NB, len(SEEDS))) for a in ARMS}
def run_score(a, s, w, k=0, rounds=None, M=TM): return float(np.mean([macro(FC[(a, s)][r][k], w, M) for r in (rounds or range(ROUNDS))]))
PT = {kind: {(a, s): run_score(a, s, ONE, **kw) for a in ARMS for s in SEEDS} for kind, kw in (("mean", {}), ("r4", dict(rounds=[ROUNDS - 1])), ("three", dict(k=1, M=TA)))}
BS = {kind: {(a, s): np.array([run_score(a, s, w, **kw) for w in W]) for a in ARMS for s in SEEDS} for kind, kw in (("mean", {}), ("r4", dict(rounds=[ROUNDS - 1])), ("three", dict(k=1, M=TA)))}
def arm(kind, a): pt = float(np.mean([PT[kind][(a, s)] for s in SEEDS])); bs = np.stack([BS[kind][(a, s)] for s in SEEDS]); return pt, bs[SD[a], np.arange(NB)[:, None]].mean(1), bs.mean(0)
def comp(kind, x, y):
    (px, bx, cxo), (py, by, cyo) = arm(kind, x), arm(kind, y); d = bx - by; dc = cxo - cyo; p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return dict(diff=round(px - py, 2), ci_cluster_seed=[round(float(v), 2) for v in np.percentile(d, [2.5, 97.5])], ci_cluster_only=[round(float(v), 2) for v in np.percentile(dc, [2.5, 97.5])], p=p)
J = dict(prereg_written=PR["written"], scored_types=len(TYPES), questions=int(dirm.sum()), clusters=C, arms={}, primary={}, secondary={}, per_type={})
for a in ARMS:
    J["arms"][a] = dict(mean_rounds=round(arm("mean", a)[0], 2), seeds={str(s): round(PT["mean"][(a, s)], 2) for s in SEEDS}, round4=round(arm("r4", a)[0], 2), three_option=round(arm("three", a)[0], 2),
                        by_round=[round(float(np.mean([macro(FC[(a, s)][r][0], ONE) for s in SEEDS])), 2) for r in range(ROUNDS)])
    J["per_type"][a] = per_type(np.mean([FC[(a, s)][r][0] for s in SEEDS for r in range(ROUNDS)], 0))
prim = {c: comp("mean", *c.split(" - ")) for c in PR["primary_comparisons"]}; order = sorted(prim, key=lambda c: prim[c]["p"]); m = len(order); run_max = 0.0
for k, c in enumerate(order): run_max = max(run_max, min(1.0, (m - k) * prim[c]["p"])); prim[c]["p_holm"] = round(run_max, 4); prim[c]["supported"] = bool(run_max < 0.05)
J["primary"] = prim
for c in ("BAL - PROP", "DEF - ONE", "DEFU - DEF"): J["secondary"][c] = dict(mean_rounds=comp("mean", *c.split(" - ")), round4=comp("r4", *c.split(" - ")), three_option=comp("three", *c.split(" - ")))
for c in PR["primary_comparisons"]: J["secondary"][c + " | round 4"] = comp("r4", *c.split(" - ")); J["secondary"][c + " | three-option"] = comp("three", *c.split(" - "))
L = [f"confirmatory test: {J['questions']} directional questions, {J['scored_types']} types, {C} clusters; pre-registered {PR['written']}"]
for a in ARMS: L.append(f"  {a:5s} mean over rounds {J['arms'][a]['mean_rounds']:5.1f}  seeds {J['arms'][a]['seeds']}  by round {J['arms'][a]['by_round']}  three-option {J['arms'][a]['three_option']:5.1f}")
for c, v in prim.items(): L.append(f"  PRIMARY {c:12s} {v['diff']:+.2f} {v['ci_cluster_seed']} p {v['p']:.4f} Holm {v['p_holm']:.4f} {'SUPPORTED' if v['supported'] else 'not supported'}")
for c, v in J["secondary"].items(): L.append(f"  secondary {c:28s} " + (f"{v['diff']:+.2f} {v['ci_cluster_seed']}" if "diff" in v else f"{v['mean_rounds']['diff']:+.2f} {v['mean_rounds']['ci_cluster_seed']}"))
json.dump(J, open(H + "out/g_conf_report.json", "w"), indent=1); open(H + "out/g_conf_report.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
