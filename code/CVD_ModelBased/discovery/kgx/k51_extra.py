#!/usr/bin/env python3
"""KG bridge — follow-up checks on the saved predictions (CPU only, no data access).
 A  does the graph hold anything the trained model does not already use?   a second-stage classifier is fitted on the VALIDATION entities from (the trained model's answer + target statistics) with and without the graph features, and scored on the TEST entities (and the other way round)
 B  graph features against target statistics, paired
 C  what kind of error is "giving the transfer answer"?   and: when the model is wrong, how often is its wrong answer the transfer answer (two wrong options exist, so 50% is what chance gives)
 D  general pattern or a specific relative?   questions where the graph-similar training entities point away from the typical pattern of the targets; and the direct test with the single graph-nearest training entity that was asked the same question
 E  answer habits carried across domains (share of 'no clear difference' answers)
 F  per unseen entity: before / after, fixed, broken
Usage: python kgx/k51_extra.py  ->  screen + out/kgx/extra_test.json"""
import sys, os, json, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
_mf = open(HERE + "/k30_modelfree.py").read().split('\nfor form in ("within", "cross"):')[0]; exec(_mf)                       # feats(), ByDomain, SIM, TR, K  (definitions only, nothing is refitted or rewritten)
sys.argv = [sys.argv[0], "test"]; exec(open(HERE + "/k50_report.py").read().split('\nprint(f"KG BRIDGE REPORT')[0].split("import kgenv as K\n")[1])   # Set (predictions + the cluster bootstrap), S, fmt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
T2 = K.T2; X = {}
def load(nm, kg, form, sp):
    f = K.OUT + f"pred_{nm}__{kg}__{form}__{sp}.json"; return np.array(json.load(open(f))["pred"]) if os.path.exists(f) else None
# ---------------------------------------------------------------- A
print("A. DOES THE GRAPH HOLD ANYTHING THE TRAINED MODEL DOES NOT ALREADY USE?\n   second stage fitted on one set of unseen entities, scored on the other; inputs: the trained model's answer (no graph in its prompt) + target statistics, with or without the graph features"); X["stack"] = {}
def stack(form, fit, score, kind, mk):
    out = {}
    for sp in (fit, score): qs = K.questions(form, sp); p = load("sft_none", "none", form, sp); out[sp] = (qs, np.array([[float(p[i] == k) for k in range(3)] + feats(q, kind) for i, q in enumerate(qs)]), np.array([q["gold"] for q in qs]), np.array([K.DOMAIN[q["fam"]] for q in qs]))
    (_, Xf, yf, df), (_, Xs, ys, ds) = out[fit], out[score]; pr = np.zeros(len(ys), int)
    for d in ("disease", "genetics", "drug"):
        if (df == d).sum() and (ds == d).sum(): pr[ds == d] = mk().fit(Xf[df == d], yf[df == d]).predict(Xs[ds == d])
    return pr
MK = {"logistic": lambda: LogisticRegression(max_iter=5000, C=0.3), "boosted trees": lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05, l2_regularization=2.0, min_samples_leaf=15, random_state=0)}
for form in ("within", "cross"):
    s = S[form]; llm = s.P["trained"]; print(f"\n  [{NAMES[form]}]  scored on the test entities; trained model alone {100 * (llm == s.g).mean():.1f}"); X["stack"][form] = {}
    for nm, mk in MK.items():
        a = stack(form, "val", "test", "blind", mk); b = stack(form, "val", "test", "kgfeat", mk); d = (b == s.g).astype(float) - (a == s.g); row = [s.ci(d)] + [s.ci(d, s.dom == x) for x in ("disease", "genetics", "drug")]
        X["stack"][form][nm] = dict(without=100 * (a == s.g).mean(), with_graph=100 * (b == s.g).mean(), diff=row); print(f"     {nm:14s} model answer + target statistics {100 * (a == s.g).mean():5.1f} | + graph features {100 * (b == s.g).mean():5.1f} | graph adds {fmt(row[0], True)}   disease {fmt(row[1], True)}  genetics {fmt(row[2], True)}  drug {fmt(row[3], True)}")
    qs = K.questions(form, "val"); gv = np.array([q["gold"] for q in qs])
    for nm, mk in MK.items(): a = stack(form, "test", "val", "blind", mk); b = stack(form, "test", "val", "kgfeat", mk); print(f"     {nm:14s} the other way round (fitted on test entities, scored on validation entities): {100 * (a == gv).mean():5.1f} -> {100 * (b == gv).mean():5.1f}  ({100 * ((b == gv).mean() - (a == gv).mean()):+.1f})")
# ---------------------------------------------------------------- B
print("\nB. GRAPH FEATURES AGAINST TARGET STATISTICS (no language model), paired"); X["graph_vs_blind"] = {}
for form, s in S.items():
    d = s.ok("graph features, no LLM") - s.ok("target statistics only"); row = [s.ci(d)] + [s.ci(d, s.dom == x) for x in ("disease", "genetics", "drug")]; X["graph_vs_blind"][form] = row; print(f"  [{NAMES[form]}]  all {fmt(row[0], True)}   disease {fmt(row[1], True)}   genetics {fmt(row[2], True)}   drug {fmt(row[3], True)}")
# ---------------------------------------------------------------- C
print("\nC. WHAT KIND OF ERROR IS 'GIVING THE TRANSFER ANSWER'?"); X["misled_kind"] = {}; LABS = ["untrained", "trained", "trained + graph", "trained + shuffled graph"]
for form, s in S.items():
    t = s.P["graph-similarity transfer, no LLM"]; g = s.g; bad = t != g; kinds = [("transfer says 'no difference', truth is a real difference", bad & (g != 2) & (t == 2)), ("transfer names the wrong option", bad & (g != 2) & (t != 2)), ("transfer names an option, truth is 'no difference'", bad & (g == 2))]
    print(f"\n  [{NAMES[form]}]  transfer answer wrong on {bad.sum()} questions"); X["misled_kind"][form] = {}
    for nm, m in kinds:
        print(f"     {nm} (n={m.sum()}):  " + "   ".join(f"{lab}: truth {100 * (s.P[lab][m] == g[m]).mean():.1f} / transfer answer {100 * (s.P[lab][m] == t[m]).mean():.1f}" for lab in LABS[:3])); X["misled_kind"][form][nm] = {lab: dict(n=int(m.sum()), truth=100 * (s.P[lab][m] == g[m]).mean(), follows=100 * (s.P[lab][m] == t[m]).mean()) for lab in LABS}
    print("     of the model's own errors on these questions, the share that is exactly the transfer answer (chance 50%):  " + "   ".join(f"{lab} {100 * (s.P[lab][bad & (s.P[lab] != g)] == t[bad & (s.P[lab] != g)]).mean():.1f} (n={int((bad & (s.P[lab] != g)).sum())})" for lab in LABS))
    X["misled_kind"][form]["share_of_errors"] = {lab: 100 * (s.P[lab][bad & (s.P[lab] != g)] == t[bad & (s.P[lab] != g)]).mean() for lab in LABS}
# ---------------------------------------------------------------- D
print("\nD. GENERAL PATTERN OR A SPECIFIC RELATIVE?"); X["pattern_or_relative"] = {}
for form, s in S.items():
    t = s.P["graph-similarity transfer, no LLM"]; b = s.P["target statistics only"]; g = s.g; X["pattern_or_relative"][form] = {}
    for nm, m in (("typical pattern of the targets is WRONG, transfer agrees with it", (b != g) & (t == b)), ("typical pattern WRONG, transfer RIGHT (relatives correct the pattern)", (b != g) & (t == g)), ("typical pattern RIGHT, transfer WRONG (relatives point away from the truth)", (b == g) & (t != g))):
        print(f"  [{NAMES[form]}]  {nm} (n={m.sum()}):  " + "   ".join(f"{lab} right {100 * (s.P[lab][m] == g[m]).mean():.1f}" for lab in LABS[:3])); X["pattern_or_relative"][form][nm] = {lab: dict(n=int(m.sum()), right=100 * (s.P[lab][m] == g[m]).mean(), with_transfer=100 * (s.P[lab][m] == t[m]).mean(), with_pattern=100 * (s.P[lab][m] == b[m]).mean()) for lab in LABS}
s = S["within"]; g = s.g; ans = collections.defaultdict(dict)
for q in K.questions("within", "train"): ans[q["pid"]][(q["fam"], q["a"], q["b"])] = q["gold"]; ans[q["pid"]][(q["fam"], q["b"], q["a"])] = {0: 1, 1: 0, 2: 2}[q["gold"]]
trents = sorted(ans); nb = np.full(len(s.qs), -1); nbsim = np.zeros(len(s.qs)); nbname = [None] * len(s.qs)
for i, q in enumerate(s.qs):
    c = sorted([(SIM.get(q["pid"], {}).get(j, 0.0), j) for j in trents if T2[j]["kind"] == T2[q["pid"]]["kind"]], reverse=True)[:5]
    for sim, j in c:
        v = ans[j].get((q["fam"], q["a"], q["b"]))
        if v is not None and sim > 0: nb[i] = v; nbsim[i] = sim; nbname[i] = j; break
cov = nb >= 0; dif = cov & (nb != g); b = s.P["target statistics only"]
print(f"\n  direct test [one entity, two targets]: the graph-nearest training entity (same kind, among the 5 nearest) that was asked the SAME question in training: found for {cov.sum()} of {len(g)} questions; its verified answer differs from the truth in {dif.sum()}")
print(f"     where the relative's answer equals the truth (n={(cov & ~dif).sum()}):  " + "   ".join(f"{lab} right {100 * (s.P[lab][cov & ~dif] == g[cov & ~dif]).mean():.1f}" for lab in LABS[:3] + ["target statistics only"]))
X["neighbour"] = {}
for nm, m in (("where the relative's answer DIFFERS from the truth", dif), ("   of these, the relative agrees with the typical pattern", dif & (nb == b)), ("   of these, the relative says something else than the typical pattern", dif & (nb != b))):
    print(f"     {nm} (n={m.sum()}):"); X["neighbour"][nm.strip()] = {}
    for lab in LABS + ["target statistics only"]: p = s.P[lab]; X["neighbour"][nm.strip()][lab] = dict(n=int(m.sum()), truth=100 * (p[m] == g[m]).mean(), relative=100 * (p[m] == nb[m]).mean()); print(f"          {lab:26s} truth {100 * (p[m] == g[m]).mean():5.1f} | the relative's answer {100 * (p[m] == nb[m]).mean():5.1f} | third {100 * ((p[m] != g[m]) & (p[m] != nb[m])).mean():5.1f}")
# ---------------------------------------------------------------- E
print("\nE. ANSWER HABITS CARRIED ACROSS DOMAINS: share of 'no clear difference' answers (%)"); X["habit"] = {}
for form, s in S.items():
    X["habit"][form] = {}
    for d in ("disease", "genetics", "drug"):
        m = s.dom == d; row = {lab: 100 * (s.P[lab][m] == 2).mean() for lab in ("untrained", "trained", "trained on disease only", "trained on genetics/drug only")}; X["habit"][form][d] = dict(truth=100 * (s.g[m] == 2).mean(), **row); print(f"  [{NAMES[form]}]  {d:9s} truth {100 * (s.g[m] == 2).mean():5.1f} | " + " | ".join(f"{k} {v:5.1f}" for k, v in row.items()))
# ---------------------------------------------------------------- F
print("\nF. PER UNSEEN ENTITY [one entity, two targets]: accuracy untrained -> trained; questions fixed / broken; of the broken, how many became 'no difference' (a missed real difference)"); s = S["within"]; rows = []
for pid in sorted({q["pid"] for q in s.qs}):
    m = np.array([q["pid"] == pid for q in s.qs]); a, c = s.P["untrained"][m], s.P["trained"][m]; gg = s.g[m]; fx = int(((a != gg) & (c == gg)).sum()); bk = (a == gg) & (c != gg); rows.append((T2[pid]["kind"], T2[pid]["entity"], int(m.sum()), 100 * (a == gg).mean(), 100 * (c == gg).mean(), fx, int(bk.sum()), int((bk & (c == 2)).sum()), 100 * (gg == 2).mean(), float(s.maxsim[m][0])))
for r in sorted(rows, key=lambda r: (r[0], r[4] - r[3])): print(f"     {r[0]:5s} {r[1]:34s} n={r[2]:4d}  {r[3]:5.1f} -> {r[4]:5.1f}  ({r[4] - r[3]:+5.1f})  fixed {r[5]:3d}  broken {r[6]:3d} (missed {r[7]:3d})   'no difference' is true in {r[8]:4.0f}%   nearest training entity sim {r[9]:.2f}")
X["per_entity"] = rows; worse = [r for r in rows if r[4] < r[3]]; print(f"     entities that got better {sum(r[4] > r[3] for r in rows)}, worse {len(worse)}, same {sum(r[4] == r[3] for r in rows)}  (of {len(rows)})")
json.dump(X, open(K.OUT + "extra_test.json", "w"), indent=1, default=float)
