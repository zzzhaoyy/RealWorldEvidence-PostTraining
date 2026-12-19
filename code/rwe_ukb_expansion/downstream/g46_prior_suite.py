#!/usr/bin/env python3
"""Plain-language questions about the general severity of two conditions, for the UNTRAINED model (2026-12-14, development analysis).
g43_links.py: one number per disease (its mean |effect| over the other targets) decides about 90% of the cohort's two-disease questions, and the trained
model ranks unseen diseases by it. Does the untrained model already hold that ordering when asked in plain words, without the cohort's estimand?
Every pair of the 96 conditions, two wordings (risk of death | general health), written in the suite format so that d10_eval.py scores them in both
option orders. 'gold' is only a place holder (the condition with the larger cohort severity); nothing is trained on this file. No cohort value is printed.
Usage: python g46_prior_suite.py -> suite_gprior.json ; then d10_eval.py --name g_prior_base --suite suite_gprior.json"""
import json, os, itertools, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; T2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json")); OUT = H + "suite_gprior.json"; assert not os.path.exists(OUT)
SYS = json.load(open(H + "suite_gtest.json"))[0]["messages"][0]["content"]
def sev(p):
    v = [abs(c["d"]) for c in T2[p]["cands"] if c["fam"] == "C2D"]; return float(np.mean(v)) if v else None
CO = sorted(p for p, v in T2.items() if v["kind"] == "cond" and sev(p) is not None)
WORD = {"death": "General medical knowledge. Which of the two conditions is the more serious illness for an adult, with the higher risk of dying in the following years?",
        "health": "General medical knowledge. Adults with which of the two conditions are in worse general health, with more other illnesses still to come?"}
S = []
for w, text in WORD.items():
    for p, q in itertools.combinations(CO, 2):
        S.append(dict(id=f"prior|{w}|{p}|{q}", set="prior_" + w, messages=[{"role": "system", "content": SYS}, {"role": "user", "content": f"{text}\n\nOptions:\nA. {T2[p]['entity']}\nB. {T2[q]['entity']}\nC. no clear difference\n\nAnswer (A, B or C):"}],
                      n_opt=3, gold=int(sev(q) > sev(p)), swap=True, core=True, meta=dict(pid=p, pid_b=q, cluster=T2[p]["cluster"], cluster_b=T2[q]["cluster"], type="prior|" + w)))
json.dump(S, open(OUT, "w")); print(len(CO), "conditions,", len(S), "questions |", S[0]["messages"][1]["content"])
