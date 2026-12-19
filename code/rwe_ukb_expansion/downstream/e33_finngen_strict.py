#!/usr/bin/env python3
"""FinnGen external suite under the stricter verdict rule (audit D5, 2026-12-12).
e31_finngen_bank.py keeps a comparison when |z| >= 3 with z = (|log HR_a| - |log HR_b|) / sqrt(se_a^2 + se_b^2). It has no practical margin, no z >= 3.5 and no
replication across folds (FinnGen publishes one estimate per endpoint pair), unlike the UK Biobank verdict rule. This script recomputes z and the margin of
every suite question from the public cells and scores the stored model outputs on
  all       the suite as built (|z| >= 3)
  strict    |z| >= 3.5 and | |log HR_a| - |log HR_b| | >= log 1.2 (the UK Biobank threshold and practical margin; replication is not available)
  dropped   the rest
Scores: forced choice between the two named options (first-order scores, as in the paper's FinnGen numbers) and pair-balanced accuracy (d25 definition: groups
with both winners; a fixed choice per group scores 50). Seed sets are averaged per question. Reads public FinnGen cells and stored scores only.
Usage: python e33_finngen_strict.py -> out/finngen_strict.json / .txt"""
import csv, json, math, os, glob, collections, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; E = H + "ext/finngen_r10/"
SEL = dict(l.rstrip("\n").split("\t") for l in open(E + "endpoints_selected.tsv")); CELL = {}
for f in glob.glob(E + "*.csv"):          # the same cell filter as e31_finngen_bank.py
    for x in csv.DictReader(open(f)):
        if x["hr_lag"] != "0": continue
        p, o = x["prior_name"], x["outcome_name"]
        if p not in SEL or o not in SEL or p == o: continue
        try: hr, lo, hi, n = float(x["hr"]), float(x["ci_min"]), float(x["ci_max"]), float(x["N"] or 0)
        except ValueError: continue
        if not (0.02 < hr < 50 and lo > 0 and math.isfinite(hi) and n >= 50): continue
        se = (math.log(hi) - math.log(lo)) / 3.92
        if se <= 0.5: CELL[(p, o)] = (math.log(hr), se)
S = json.load(open(H + "suite_fin.json")); MARGIN = math.log(1.2)
def stat(x):
    m = x["meta"]; c = (CELL[(m["pid"], m["target"])], CELL[(m["pid_b"], m["target"])]) if "pid_b" in m else (CELL[(m["pid"], m["a"])], CELL[(m["pid"], m["b"])])
    assert all(abs(math.exp(c[i][0]) - m["hr"][i]) < 1e-6 * max(1, m["hr"][i]) for i in (0, 1)), x["id"]          # the cells are those the suite was built from
    d = abs(c[0][0]) - abs(c[1][0]); z = d / math.hypot(c[0][1], c[1][1]); assert abs(z) >= 3 and (z > 0) == (x["gold"] == 0), x["id"]
    return abs(z), abs(d), (c[0][0] > 0) != (c[1][0] > 0)
ST = {x["id"]: stat(x) for x in S}
strict = {i: z >= 3.5 and d >= MARGIN for i, (z, d, _) in ST.items()}
SETS = dict(base=["fin_base"], ukbmimic=["fin_sft_s0", "fin_sft_s1"], aou=[f"fin_aou2_sft_s{s}" for s in range(4)], joint=[f"fin_aou2_joint_s{s}" for s in range(3)], mimic_only=["fin_mimic_only"])
SC = {r: (lambda d: dict(zip(d["ids"], d["s0"])))(json.load(open(H + f"out/{r}.json"))) for v in SETS.values() for r in v}
def key(x): m = x["meta"]; return tuple(sorted((m["pid"], m["pid_b"]) if "pid_b" in m else (m["a"], m["b"])))
def win(x): m = x["meta"]; return [m["pid"], m["pid_b"]][x["gold"]] if "pid_b" in m else [m["a"], m["b"]][x["gold"]]
def scores(Q, runs):
    v = np.mean([[float(int(np.argmax(SC[r][x["id"]][:2])) == x["gold"]) for x in Q] for r in runs], 0); G = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, x in enumerate(Q): G[key(x)][win(x)].append(i)
    num = den = 0.0; ng = 0
    for g in G.values():
        if len(g) != 2: continue
        a, b = (np.array(i) for i in g.values()); n = min(len(a), len(b)); num += n * (v[a].mean() + v[b].mean()) / 2; den += n; ng += 1
    return round(100 * float(v.mean()), 2), round(100 * num / den, 2) if den else None, ng
J = dict(rule=dict(suite="|z| >= 3", strict="|z| >= 3.5 and |difference of |log HR|| >= log 1.2", margin=MARGIN), counts={}, scores={}); L = []
for st in ("fin_within", "fin_cross"):
    X = [x for x in S if x["set"] == st]; z = np.array([ST[x["id"]][0] for x in X]); d = np.array([ST[x["id"]][1] for x in X])
    J["counts"][st] = dict(n=len(X), z_below_3p5=int((z < 3.5).sum()), margin_below=int((d < MARGIN).sum()), strict=int(sum(strict[x["id"]] for x in X)), opposite_signs=int(sum(ST[x["id"]][2] for x in X)))
    L.append(f"{st}: " + json.dumps(J["counts"][st]))
    for sub, f in (("all", lambda x: True), ("strict", lambda x: strict[x["id"]]), ("dropped", lambda x: not strict[x["id"]])):
        Q = [x for x in X if f(x)]; J["scores"][f"{st}|{sub}"] = {s: scores(Q, r) for s, r in SETS.items()}
        L.append(f"  {sub:8s} n {len(Q):5d} | " + "  ".join(f"{s} fc {v[0]:5.1f} pba {v[1] if v[1] is not None else float('nan'):5.1f} ({v[2]} groups)" for s, v in J["scores"][f"{st}|{sub}"].items()))
J["counts"]["total"] = {k: sum(J["counts"][st][k] for st in ("fin_within", "fin_cross")) for k in ("n", "z_below_3p5", "margin_below", "strict", "opposite_signs")}
L.append("total: " + json.dumps(J["counts"]["total"]))
json.dump(J, open(H + "out/finngen_strict.json", "w"), indent=1); open(H + "out/finngen_strict.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
