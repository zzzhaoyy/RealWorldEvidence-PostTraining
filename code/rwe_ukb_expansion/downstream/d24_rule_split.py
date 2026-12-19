#!/usr/bin/env python3
"""Forced choice (chance 50) of any runs, with the one-entity questions split by whether the entity-blind 'target rule' is right (same rule as d23_direction.py, section B2).
Columns: UKB one-entity all / rule right / rule wrong; UKB two-entity; MIMIC one-entity all / rule right / rule wrong; MIMIC two-entity; share of 'no clear difference' answers on
the directional UKB questions. The last three columns give the model's ACTUAL three-option answer on the UKB one-entity questions (rule right / rule wrong) and the share
of 'no clear difference' answers where the rule is wrong: forced choice hides those answers (2026-12-02: SFT 9.6k forced choice 61.0 -> 71.1 on rule-wrong, three-option
57.3 -> 57.7). MIMIC uses the core subset that the div_* runs answer. Aggregates only.
Usage: python d24_rule_split.py <run> [<run> ...]     (a name ending in '*' averages the run and its replicates _r1, _r2 / _s0, _s1, _s2)
       python d24_rule_split.py --json                  the counter-rule experiment (control K7_all, RB, RX; t15_build_rule.py) -> out/rule_runs.json (read by pt2_numbers.py)"""
import json, os, sys, collections, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; S = json.load(open(H + "suite.json"))
_t = collections.defaultdict(list); T2 = json.load(open(D + "out/rl/table2.json")); MG = json.load(open(D + "out/mimic/grid.json")); MS = json.load(open(D + "out/mimic/split.json"))
for p, v in T2.items():
    if v["split"] == "train":
        for c in v["cands"]: _t[("ukb", c["fam"], c["target"])].append(abs(c["d"]))
for f in MG:
    for e in MG[f]:
        if MS.get(e, {}).get("split") == "train":
            for g, c in MG[f][e].items():
                if isinstance(c, dict) and c.get("D"): _t[("mimic", f, g)].append(abs(c["D"][0]))
TYP = {k: float(np.median(v)) for k, v in _t.items() if len(v) >= (1 if k[0] == "ukb" else 3)}
def rule(x):
    m = x["meta"]; co = "ukb" if x["set"].startswith("ukb") else "mimic"; a, b = TYP.get((co, m["family"], m["a"])), TYP.get((co, m["family"], m["b"]))
    return 0.5 if a is None or b is None or a == b else float((0 if a > b else 1) == x["gold"])
Q = {k: [x for x in S if x["core"] and x["set"] == s and x["gold"] != 2] for k, s in (("UW", "ukb_test_within"), ("UX", "ukb_test_cross"), ("MW", "mimic_test_within"), ("MX", "mimic_test_cross"))}
R = {k: np.array([rule(x) for x in Q[k]]) for k in ("UW", "MW")}
def one(a):
    d = json.load(open(H + f"out/{a}.json")); s = dict(zip(d["ids"], d["s0"])); p = dict(zip(d["ids"], d["pred"])); v = {k: np.array([float(int(np.argmax(s[x["id"]][:2])) == x["gold"]) for x in Q[k]]) for k in Q}
    return [100 * v["UW"].mean(), 100 * v["UW"][R["UW"] == 1].mean(), 100 * v["UW"][R["UW"] == 0].mean(), 100 * v["UX"].mean(), 100 * v["MW"].mean(), 100 * v["MW"][R["MW"] == 1].mean(), 100 * v["MW"][R["MW"] == 0].mean(), 100 * v["MX"].mean(), 100 * np.mean([p[x["id"]] == 2 for x in Q["UW"] + Q["UX"]])] + [100 * np.mean([p[x["id"]] == x["gold"] for x, r in zip(Q["UW"], R["UW"]) if r == k]) for k in (1, 0)] + [100 * np.mean([p[x["id"]] == 2 for x, r in zip(Q["UW"], R["UW"]) if r == 0])]
HEAD = ["UKB 1-ent", "rule ok", "rule wrong", "UKB 2-ent", "MIM 1-ent", "rule ok", "rule wrong", "MIM 2-ent", "says none", "3opt ok", "3opt wrong", "none|wrong"]
print(f"{'questions':22s}{'':5s}" + "".join(f"{n:>11d}" for n in (len(Q["UW"]), int((R["UW"] == 1).sum()), int((R["UW"] == 0).sum()), len(Q["UX"]), len(Q["MW"]), int((R["MW"] == 1).sum()), int((R["MW"] == 0).sum()), len(Q["MX"]))))
print(f"{'':22s}{'runs':>5s}" + "".join(f"{h:>11s}" for h in HEAD)); print(f"{'target rule, no model':22s}{'':5s}" + "".join(f"{v:11.1f}" for v in (100 * R["UW"].mean(), 100.0, 0.0, 50.0, 100 * R["MW"].mean(), 100.0, 0.0, 50.0)))
def runs_of(a): return [b for b in ([a] if not a.endswith("*") else [a[:-1]] + [a[:-1] + suf for suf in ("_r1", "_r2", "_s0", "_s1", "_s2")]) if os.path.exists(H + f"out/{b}.json")]
if sys.argv[1:] == ["--json"]:
    sys.path.insert(0, D + "kgx"); import kgenv as K
    BYQ = {q["qid"]: q for q in K.questions("within", "train")}
    def share(name):   # share of counter-rule questions among the directional one-entity questions of a training file (same rule as above, UK Biobank)
        c = collections.Counter()
        for r in json.load(open(H + f"train/{name}.json")):
            if r["form"] != "within" or r["gold"] == 2: continue
            q = BYQ[r["qid"]]; x, y = TYP.get(("ukb", q["fam"], q["a"])), TYP.get(("ukb", q["fam"], q["b"]))
            if x is not None and y is not None and x != y: c[(0 if x > y else 1) == q["gold"]] += 1
        return 100 * c[False] / (c[False] + c[True]), c[False], c[False] + c[True]
    O = {"head": HEAD, "n": dict(rule_right=int((R["UW"] == 1).sum()), rule_wrong=int((R["UW"] == 0).sum())), "arms": {}}
    for arm, pat, first in (("ctl", "div_K7_all*", "K7_all"), ("half", "div_RB*", "RB_s0"), ("most", "div_RX*", "RX_s0")):
        rs = runs_of(pat); V = [one(b) for b in rs]; sh = share(first); O["arms"][arm] = dict(runs=rs, values=[[float(x) for x in v] for v in V], mean=[float(x) for x in np.mean(V, axis=0)], share=sh[0], counter=sh[1], directional=sh[2])
        print(f"{arm:5s} {len(rs)} runs | counter-rule share in training {sh[0]:.1f}% ({sh[1]} of {sh[2]}) | " + "  ".join(f"{h} {x:.1f}" for h, x in zip(HEAD, O["arms"][arm]["mean"])))
    json.dump(O, open(H + "out/rule_runs.json", "w"), indent=1); print("-> out/rule_runs.json"); sys.exit()
for a in sys.argv[1:]:
    runs = runs_of(a)
    runs = [b for b in runs if os.path.exists(H + f"out/{b}.json")]
    if not runs: print(f"{a:22s}  (not finished)"); continue
    m = np.mean([one(b) for b in runs], axis=0); print(f"{a:22s}{len(runs):5d}" + "".join(f"{v:11.1f}" for v in m))
