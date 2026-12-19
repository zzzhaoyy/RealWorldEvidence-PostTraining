"""Analyses asked for by the third review of the RWE post-training paper (2026-12-08). Aggregates only -> out/review3_analyses.json.
A  target rule on the derived two-target comparisons (the set behind drvAlldW / tab:rl), next to the 'typical value' reference used in the paper.
B  prior-contradicting test subset: UK Biobank directional comparisons that BOTH other untrained backbones (Qwen2.5-14B, Qwen3-14B) get wrong in forced choice.
   On it: untrained 7B, SFT (mean of seeds 0/1), questions-in-groups true answers (GX, 3 runs) vs permuted (WGX, 3 runs). Selection uses other models,
   so the 7B rows are not selected on, but they share priors with the selectors (regression toward 50 is expected for the untrained 7B).
C  nearest-entity lookup, no language model: answer a test question from the training answers of the most similar training entity (character 3-gram TF-IDF
   of the entity name, same kind), k = 1 and a k = 5 vote; forced choice and pair-balanced (d25).
D  RL tie-break baseline: the matched supervised controls of the number model (graded/fx_sup_s*, audit redo of 2026-12-12) with each tie (equal numbers) broken by the
   target rule (two-target only), against RL from the same start (graded/fx_rl_s*).
Intervals: clusters of test entities resampled (d25 scheme), 2,000 draws."""
import json, os, sys, re, collections, numpy as np
H = "/path/to/workspace/rwe_ukb_expansion_20261130/downstream/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; GZ = "/path/to/workspace/rwe_ukb_expansion_20261130/graded/"
sys.argv = [sys.argv[0]]; sys.path.insert(0, H); import d25_within_pair as P
S = json.load(open(H + "suite.json")); J = {}
# target rule, exactly as d23 (UK Biobank part)
_t = collections.defaultdict(list); T2 = json.load(open(D + "out/rl/table2.json"))
for p, v in T2.items():
    if v["split"] == "train":
        for c in v["cands"]: _t[(c["fam"], c["target"])].append(abs(c["d"]))
TYP = {k: float(np.median(v)) for k, v in _t.items()}
def rule_ok(fam, a, b, gold):          # gold 0 = a wins
    x, y = TYP.get((fam, a)), TYP.get((fam, b)); return 0.5 if x is None or y is None or x == y else float((0 if x > y else 1) == gold)
def wboot(Q, vals, n=2000):
    C = [P.cl(x) if "meta" in x else list(dict.fromkeys(x["_cl"])) for x in Q]; names = sorted({c for cs in C for c in cs}); ix = {c: i for i, c in enumerate(names)}; K = max(len(c) for c in C); M = np.full((len(Q), K), len(names))
    for r, cs in enumerate(C): M[r, :len(cs)] = [ix[c] for c in cs]
    rng = np.random.default_rng(0); out = []
    for _ in range(n):
        m = np.append(np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)), 1).astype(float); w = m[M].prod(1)
        if w.sum(): out.append(100 * (vals * w).sum() / w.sum())
    return [round(100 * float(vals.mean()), 2), round(float(np.percentile(out, 2.5)), 2), round(float(np.percentile(out, 97.5)), 2)]
# ---------- A
G = lambda a, d="out": json.load(open(GZ + f"{d}/{a}.json"))
d0 = [d for d in G("sft_all2")["derived"] if d["form"] == "within"]
ra = np.array([rule_ok(d["fam"], d["a"].split("|")[-1], d["b"].split("|")[-1], d["gold"]) for d in d0])
J["A"] = dict(n=len(d0), target_rule=100 * float(ra.mean()), typical_value_ref=100 * float(np.mean([d["typical_ok"] for d in d0])), rule_undecided=int((ra == 0.5).sum()))
for a in ("alld", "sft_all2"): J["A"][a] = 100 * float(np.mean([d["ok"] for d in G(a)["derived"] if d["form"] == "within"]))
QA = [dict(_cl=[d["cluster"]] + ([d["cluster_b"]] if d.get("cluster_b") else [])) for d in d0]
for a in ("alld", "sft_all2"): J["A"][a + "_minus_rule"] = wboot(QA, np.array([d["ok"] for d in G(a)["derived"] if d["form"] == "within"]) - ra)
# ---------- B
def s0(run): d = json.load(open(H + f"out/{run}.json")); return dict(zip(d["ids"], d["s0"]))
SC = {r: s0(r) for r in ("base", "base14", "base_q3", "sft_s0", "sft_s1", "sft_GX", "sft_GX_s1", "sft_GX_s2", "sft_WGX", "sft_WGX_s1", "sft_WGX_s2")}
fcr = lambda r, x: float(int(np.argmax(SC[r][x["id"]][:2])) == x["gold"])
ARM = {"base": ["base"], "sft": ["sft_s0", "sft_s1"], "gx": ["sft_GX", "sft_GX_s1", "sft_GX_s2"], "wgx": ["sft_WGX", "sft_WGX_s1", "sft_WGX_s2"]}
J["B"] = {}
for st, f in (("ukb_test_within", "one"), ("ukb_test_cross", "two")):
    Q = [x for x in S if x["core"] and x["set"] == st and x["gold"] != 2]; sub = [x for x in Q if fcr("base14", x) == 0 and fcr("base_q3", x) == 0]
    V = {a: np.array([np.mean([fcr(r, x) for r in rs]) for x in sub]) for a, rs in ARM.items()}
    o = {"n_all": len(Q), "n_sub": len(sub), "rule_on_sub": (100 * float(np.mean([rule_ok(x["meta"]["family"], x["meta"]["a"], x["meta"]["b"], x["gold"]) for x in sub])) if f == "one" else 50.0)}
    for a in ARM: o[a] = wboot(sub, V[a])
    for a, b in (("sft", "base"), ("gx", "wgx"), ("sft", "wgx")): o[f"{a}-{b}"] = wboot(sub, V[a] - V[b])
    J["B"][f] = o
# ---------- C nearest-entity lookup from the training answers
T = [r for r in json.load(open(H + "train/sft_max.json")) if r["cohort"] == "ukb" and r["source_split"] == "train" and r["form"] in ("within", "cross")]
def opts(u): L = u.split("\n\nOptions:\n", 1)[1].split("\n\n")[0].split("\n"); return L[0][3:], L[1][3:]
one = collections.defaultdict(dict); two = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
for r in T:
    m = r["messages"]; m = m if isinstance(m, list) else eval(m); oa, ob = opts(m[1]["content"]); g = int(r["gold"])
    p = r["id"].split("|")
    if r["form"] == "within":
        ent, fam = p[2], p[3]
        if g != 2: one[(fam, ent)][frozenset((oa, ob))] = (oa, ob)[g]
    else:
        fam, tgt = p[3], p[4]
        if g != 2: w, l = ((oa, ob) if g == 0 else (ob, oa)); two[(fam, tgt)][w][0] += 1; two[(fam, tgt)][l][1] += 1
NAME = {}
for p, v in T2.items(): NAME[p] = v["entity"]
def grams(s): s = " " + re.sub(r"[_\-]+", " ", s.lower()) + " "; return collections.Counter(s[i:i + 3] for i in range(len(s) - 2))
TRAIN_ENT = [p for p, v in T2.items() if v["split"] == "train"]
DF = collections.Counter(g for p in TRAIN_ENT for g in set(grams(NAME[p])))
def vec(p): c = grams(NAME.get(p, p.split("_", 1)[-1])); v = {g: n * np.log((1 + len(TRAIN_ENT)) / (1 + DF.get(g, 0))) for g, n in c.items()}; z = np.sqrt(sum(x * x for x in v.values())) or 1.0; return {g: x / z for g, x in v.items()}
VT = {p: vec(p) for p in TRAIN_ENT}
def nearest(p, cands, k):
    v = vec(p); sc = sorted(((sum(v.get(g, 0) * w for g, w in VT[q].items()), q) for q in cands if q[0] == p[0]), reverse=True); return [q for _, q in sc[:k]]
# map readable entity names in two-entity options back to problem ids
RN = {}
for p, v in T2.items(): RN[v["entity"]] = p
J["C"] = {}
for k in (1, 5):
    for st, f, co in (("ukb_test_within", "one", "UKB one-entity"), ("ukb_test_cross", "two", "UKB two-entity")):
        Q = P.DATA[co]["Q"]; val = []
        for x in Q:
            m = x["meta"]; fam = m["family"]
            if f == "one":
                cands = [q for q in TRAIN_ENT if frozenset((m["a"], m["b"])) in one.get((fam, q), {})]
                nb = nearest(m["pid"], cands, k); votes = collections.Counter(one[(fam, q)][frozenset((m["a"], m["b"]))] for q in nb)
                if not votes: val.append(rule_ok(fam, m["a"], m["b"], x["gold"])); continue
                top = votes.most_common(); win = top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else None
                val.append(0.5 if win is None else float((0 if win == m["a"] else 1) == x["gold"]))
            else:
                W = two.get((fam, m["target"]), {}); cands = [q for q in TRAIN_ENT if NAME[q] in W]
                def score(pid):
                    nb = nearest(pid, cands, k); w = sum(W[NAME[q]][0] for q in nb); l = sum(W[NAME[q]][1] for q in nb); return None if w + l == 0 else w / (w + l)
                sa, sb = score(m["pid"]), score(m["pid_b"])
                val.append(0.5 if sa is None or sb is None or sa == sb else float((0 if sa > sb else 1) == x["gold"]))
        v = np.array(val); J["C"][f"k{k}|{f}"] = dict(fc=wboot(Q, v), bal=P.bal(v, P.DATA[co]["G"]))
# ---------- D RL tie-break baseline (test, two-target derived comparisons)
SU = ["fx_sup_s0", "fx_sup_s1", "fx_sup_s2"]; RL = ["fx_rl_s0", "fx_rl_s1", "fx_rl_s2"]      # 2026-12-12 (audit R01 / T1-T3): the redo grid, matched supervised control, seeds 0-2
R = {a: [d for d in G(a)["derived"] if d["form"] == "within"] for a in SU + RL}
ok = {a: np.array([d["ok"] for d in R[a]]) for a in R}; rr = np.array([rule_ok(d["fam"], d["a"].split("|")[-1], d["b"].split("|")[-1], d["gold"]) for d in R[SU[0]]])
tb = {a: np.where(ok[a] == 0.5, rr, ok[a]) for a in SU}
Qd = [dict(_cl=[d["cluster"]] + ([d["cluster_b"]] if d.get("cluster_b") else [])) for d in R[SU[0]]]
su, rl, sut = np.mean([ok[a] for a in SU], 0), np.mean([ok[a] for a in RL], 0), np.mean([tb[a] for a in SU], 0)
J["D"] = dict(sup=wboot(Qd, su), rl=wboot(Qd, rl), sup_rule_tiebreak=wboot(Qd, sut), rl_minus_sup=wboot(Qd, rl - su), rl_minus_sup_tiebreak=wboot(Qd, rl - sut),
              tie_share_sup=100 * float(np.mean([(ok[a] == 0.5).mean() for a in SU])), rule_right_on_sup_ties=100 * float(np.mean([rr[ok[a] == 0.5].mean() for a in SU])))
p = H + "out/review3_analyses.json"; json.dump(J, open(p, "w"), indent=1); os.chmod(p, 0o600); print(json.dumps(J, indent=1))
