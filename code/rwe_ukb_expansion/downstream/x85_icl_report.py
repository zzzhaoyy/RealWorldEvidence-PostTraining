"""In-context baseline vs training on the UK Biobank comparison test (2026-12-08). Arms (downstream/out/<arm>.json from d10_eval.py):
base / base14 (closed-book, no rule), icl_base_rule (rule in the system prompt), icl_base_ruleex / icl_base14_ruleex (rule + 8 solved training questions,
x84_icl_suite.py), sft = mean of sft_s0 and sft_s1. Metrics per form (one-entity = two targets, two-entity = two entities):
  fc    forced choice on directional questions, original option order (argmax of the A/B scores in s0), as in the paper's Table 1
  bal   pair-balanced forced choice (d25_within_pair.bal), 50 for a fixed semantic choice per pair independent of the varying entity/target and option order
  three three-option accuracy on all core questions with the position-free answer 'pred' (as tab:three), and 'none' = share answered 'no clear difference'
Paired differences: clusters of test entities resampled (d25 scheme), 2,000 draws. Output out/icl_report.json (aggregates only)."""
import json, os, sys, numpy as np
H = "/path/to/workspace/rwe_ukb_expansion_20261130/downstream/"; sys.argv = [sys.argv[0]]; sys.path.insert(0, H)
import d25_within_pair as P
S = json.load(open(H + "suite.json"))
ARMS = {"base": ["base"], "base14": ["base14"], "icl_base_rule": ["icl_base_rule"], "icl_base_ruleex": ["icl_base_ruleex"], "icl_base14_ruleex": ["icl_base14_ruleex"], "icl_base_retr": ["icl_base_retr"], "sft": ["sft_s0", "sft_s1"]}   # icl_base_retr: rule + 8 most similar solved training questions (x89)
ARMS = {k: v for k, v in ARMS.items() if all(os.path.exists(H + f"out/{r}.json") for r in v)}
L = {}
def load(r):
    if r not in L: d = json.load(open(H + f"out/{r}.json")); L[r] = (dict(zip(d["ids"], d["s0"])), dict(zip(d["ids"], d["pred"])))
    return L[r]
FORMS = {"one": ("ukb_test_within", "UKB one-entity"), "two": ("ukb_test_cross", "UKB two-entity")}
def qall(st): return [x for x in S if x["core"] and x["set"] == st]
def vec(arm, Q, what):
    out = []
    for r in ARMS[arm]:
        s0, pr = load(r)
        if what == "fc": out.append([float(int(np.argmax(s0[x["id"]][:2])) == x["gold"]) for x in Q])
        elif what == "three": out.append([float(pr[x["id"]] == x["gold"]) for x in Q])
        elif what == "none": out.append([float(pr[x["id"]] == 2) for x in Q])
    return np.mean(out, 0)
def wgen(Q, n=2000):
    C = [P.cl(x) for x in Q]; names = sorted({c for cs in C for c in cs}); ix = {c: i for i, c in enumerate(names)}; K = max(len(c) for c in C); M = np.full((len(Q), K), len(names))
    for r, cs in enumerate(C): M[r, :len(cs)] = [ix[c] for c in cs]
    rng = np.random.default_rng(0)
    for _ in range(n): m = np.append(np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)), 1).astype(float); yield m[M].prod(1)
J = {"arms": {}, "diff": {}, "runs": ARMS}
for f, (st, co) in FORMS.items():
    Qd = [x for x in qall(st) if x["gold"] != 2]; Qa = qall(st); assert [x["id"] for x in Qd] == [x["id"] for x in P.DATA[co]["Q"]]
    V = {a: {"fc": vec(a, Qd, "fc"), "three": vec(a, Qa, "three"), "none": vec(a, Qa, "none")} for a in ARMS}
    for a in ARMS: J["arms"][f"{a}|{f}"] = dict(fc=100 * V[a]["fc"].mean(), bal=P.bal(V[a]["fc"], P.DATA[co]["G"]), three=100 * V[a]["three"].mean(), none=100 * V[a]["none"].mean())
    Wd = list(wgen(Qd)); Wa = list(wgen(Qa)); Wb = list(P.weights(co))
    for a, b in (("icl_base_rule", "base"), ("icl_base_ruleex", "base"), ("icl_base_ruleex", "icl_base_rule"), ("sft", "icl_base_ruleex"), ("sft", "base"), ("icl_base14_ruleex", "base14"), ("sft", "icl_base14_ruleex"), ("icl_base_retr", "base"), ("icl_base_retr", "icl_base_ruleex"), ("sft", "icl_base_retr")):
        if a not in ARMS or b not in ARMS: continue
        o = {}
        for m_, W in (("fc", Wd), ("three", Wa)):
            d = V[a][m_] - V[b][m_]; bs = [100 * (d * w).sum() / w.sum() for w in W if w.sum() > 0]; o[m_] = [100 * d.mean(), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        G = P.DATA[co]["G"]; bs = [P.bal(V[a]["fc"], G, w) - P.bal(V[b]["fc"], G, w) for w in Wb]; bs = [x for x in bs if x == x]
        o["bal"] = [P.bal(V[a]["fc"], G) - P.bal(V[b]["fc"], G), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        J["diff"][f"{a}-{b}|{f}"] = {k: [round(x, 2) for x in v] for k, v in o.items()}
p = H + "out/icl_report.json"; json.dump(J, open(p, "w"), indent=1); os.chmod(p, 0o600)
print(f"{'arm|form':28s}{'fc':>7s}{'bal':>7s}{'three':>7s}{'none':>7s}")
for k, v in J["arms"].items(): print(f"{k:28s}{v['fc']:7.1f}{v['bal']:7.1f}{v['three']:7.1f}{v['none']:7.1f}")
for k, v in J["diff"].items(): print(f"{k:36s}", "  ".join(f"{m} {x[0]:+.1f} [{x[1]:+.1f}, {x[2]:+.1f}]" for m, x in v.items()))
