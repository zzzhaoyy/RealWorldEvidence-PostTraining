#!/usr/bin/env python3
"""Context questions: what would 'know the entity's OVERALL effect size and one entity-blind rule about the group' score?
Reference for the question whether a context answer needs knowledge of the entity. For the 'size' form (rate ratio above 2, between 1.2 and 2, below 1.2
inside a group) it predicts the rate ratio inside a group as   overall log rate ratio of this entity and outcome  x  k[grouping variable][group],
where k is the median ratio (group estimate / overall estimate) over the TRAINING entities, and reads the answer off the thresholds.
The overall estimate is the discovery-region aggregate of discovery/out/subgroup*/grid.json ('main'). It is an ORACLE for the entity part (a model does not have
this number), so the score is a ceiling for 'entity effect size + group rule', to set beside the entity-blind group rule of cx22_rule_ref.py.
Aggregates only. Output drugbench/out/{cx,cs}_oracle.json (size questions only) and a printed table.
Usage: python cx23_effect_size_oracle.py"""
import collections, json, math, os, statistics
H = os.path.dirname(os.path.abspath(__file__)) + "/"; B = os.path.dirname(H.rstrip("/")) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/out/"
T2 = json.load(open(D + "rl/table2.json")); MAIN = {}; EST = {}
for g in ("subgroup/grid.json", "subgroup_v2/grid.json"):
    for pid, cells in json.load(open(D + g)).items():
        for c in cells:
            if c["fam"] == "C2D": MAIN[(pid, c["target"])] = c["main"][0]; EST[(pid, c["mod"], c["target"])] = (c["est"][0][0], c["est"][1][0])
K = collections.defaultdict(list)
for (pid, mod, t), e in EST.items():
    m = MAIN[(pid, t)]
    if T2[pid]["split"] == "train" and m > math.log(1.2):
        for g in (0, 1): K[(mod, g)].append(e[g] / m)
K = {k: statistics.median(v) for k, v in K.items()}
print("median ratio (group estimate / overall estimate) over training entities:", {f"{m}|{g}": round(v, 2) for (m, g), v in sorted(K.items())})
def band(x): return 0 if x > math.log(2) else 1 if x > math.log(1.2) else 2
for prefix, suite in (("cx", "suite_cx.json"), ("cs", "suite_cx_stable.json")):
    S = [x for x in json.load(open(H + suite)) if x["mode"] == "letter" and x["meta"].get("form") == "size"]; res = {}; blind = {}
    for x in S:
        _, _, pid, fam, mod, t, g = x["id"].split("|"); g = int(g[1]); m = MAIN.get((pid, t))
        res[x["id"]] = dict(pred=band(m * K[(mod, g)]) if m is not None and (mod, g) in K else -1); blind[x["id"]] = band(m) if m is not None else -1
    P = collections.defaultdict(list)
    for x in S: P[x["meta"]["pair"]].append(x)
    acc = lambda R: round(100 * sum(all((R[x["id"]]["pred"] if isinstance(R[x["id"]], dict) else R[x["id"]]) == x["gold"] for x in v) for v in P.values()) / len(P), 1)
    json.dump(dict(name=f"{prefix}_oracle", model="overall effect size (oracle) x entity-blind group factor", suite=suite, res=res), open(B + f"drugbench/out/{prefix}_oracle.json", "w"))
    print(prefix, "size pairs", len(P), "| pair accuracy: overall size x group factor", acc(res), "| overall size alone (ignores the group)", acc(blind), flush=True)
