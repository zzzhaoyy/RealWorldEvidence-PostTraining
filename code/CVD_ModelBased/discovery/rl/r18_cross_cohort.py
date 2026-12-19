#!/usr/bin/env python3
"""RL trial v2 — do the two cohorts agree? Compares the UK Biobank table with the All of Us table candidate by candidate (same entity, family and target). No model, no data access.
Usage: python rl/r18_cross_cohort.py <table2_aou.json> [table2.json of UK Biobank]"""
import sys, os, json, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); A = json.load(open(sys.argv[1])); U = json.load(open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(HERE), "out", "rl", "table2.json")))
name = {0: "up", 1: "down", 2: "none"}; rows = []
for pid, x in A.items():
    u = {(c["fam"], c["target"]): c for c in U.get(pid, {}).get("cands", [])}
    for c in x["cands"]:
        k = (c["fam"], c["target"])
        if k in u: rows.append((x["split"], c["fam"], u[k], c))
print("candidates estimable in both cohorts:", len(rows), "| All of Us only:", sum(len(x["cands"]) for x in A.values()) - len(rows), "| UK Biobank only:", sum(len(x["cands"]) for x in U.values()) - len(rows))
for fam in sorted({r[1] for r in rows}):
    rr = [r for r in rows if r[1] == fam]; both = [(u["label2"], a["label2"]) for _, _, u, a in rr if u["label2"] in (0, 1, 2) and a["label2"] in (0, 1, 2)]
    dirU = [(u["label2"], a["label2"]) for _, _, u, a in rr if u["label2"] in (0, 1)]; conf = sum(a == u for u, a in dirU); opp = sum(a in (0, 1) and a != u for u, a in dirU); none = sum(a == 2 for u, a in dirU)
    d = np.corrcoef([u["d"] for _, _, u, a in rr], [a["d"] for _, _, u, a in rr])[0, 1] if len(rr) > 2 else float("nan")
    rc = np.corrcoef([u["r2"] for _, _, u, a in rr], [a["r2"] for _, _, u, a in rr])[0, 1] if len(rr) > 2 else float("nan")
    print(f"{fam}: n {len(rr)} | decided in both {len(both)}, same conclusion {sum(a == b for a, b in both)} | UK Biobank directional {len(dirU)}: same in All of Us {conf}, opposite {opp}, 'none' {none}, undecided {len(dirU) - conf - opp - none} | correlation of estimates {d:.2f}, of rewards {rc:.2f}")
