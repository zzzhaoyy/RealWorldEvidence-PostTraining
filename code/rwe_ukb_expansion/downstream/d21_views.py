#!/usr/bin/env python3
"""Downstream suite, extra views from the saved answers (CPU only; no patient data).
  V1  RWE-Q science comparisons (v4 + add-on) by scientific use, questions whose entity is NOT a training entity (unseen or no named entity)
  V2  knowing when there is no difference: on the UK Biobank test questions, how many true 'no clear difference' are found, and how many 'no clear difference' answers are right
  V3  robustness to the order of the options: share of questions answered the same way as shown and position-free
Usage: python d21_views.py  ->  views.txt"""
import json, os, glob, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; S = json.load(open(HERE + "suite.json")); ID = {x["id"]: x for x in S}; P, PO = {}, {}
for f in sorted(glob.glob(HERE + "out/*.json")):
    d = json.load(open(f))
    if isinstance(d, dict) and "ids" in d and "pred" in d and not d["name"].startswith("div_"): P[d["name"]] = dict(zip(d["ids"], d["pred"])); PO[d["name"]] = dict(zip(d["ids"], d["pred_orig"]))
ORDER = ["base", "ukb_only", "mimic_only", "sft_s0", "sft_s1", "sft_all", "sft_max", "rl_v2", "base14", "sft14"]; arms = [a for a in ORDER if a in P]
lines = []
def L(s=""): print(s); lines.append(s)
USE = {"DD1": "A1", "DD2": "A1", "DD3": "A1", "RP1": "A2", "RP2": "A3", "SF1": "A5", "SF2": "A5", "SF3": "A5", "DD4": "B1", "DD5": "B1", "DM5": "B2", "DM6": "B2", "DM7": "B3", "DM8": "B3", "SU3": "B3", "RP3": "B3",
       "CP1": "B4", "CP2": "B4", "CP3": "B4", "CP4": "B4", "DM1": "C1", "DM2": "C2", "DM3": "C3", "DM4": "C3", "SU1": "C4", "SU2": "C4"}
NAME = {"A1": "target validation (genetics)", "A2": "treatment response, in whom", "A3": "repurposing / off-target", "A5": "drug safety", "B1": "prognostic markers, residual risk", "B2": "early signals before diagnosis", "B3": "disease course, trajectories",
        "B4": "prediction models", "C1": "risk factors, in whom", "C2": "consequences of a disease", "C3": "mediating mechanisms", "C4": "patient subtypes"}
V = [x for x in S if x["set"] in ("v4", "v4b") and x["meta"]["entity_status"] != "train"]
L("V1. RWE-Q science comparisons by scientific use; only questions whose entity is not a training entity. Accuracy (%).")
L(f"  {'use':40s}{'n':>5s}{'commonest':>10s}" + "".join(f"{a:>10s}" for a in arms))
for u in sorted(NAME):
    q = [x for x in V if USE[x["meta"]["family"]] == u]
    if not q: continue
    g = np.array([x["gold"] for x in q]); L(f"  {u + ' ' + NAME[u]:40s}{len(q):5d}{100 * max(np.bincount(g)) / len(g):10.1f}" + "".join(f"{100 * np.mean([P[a][x['id']] == x['gold'] for x in q]):10.1f}" for a in arms))
g = np.array([x["gold"] for x in V]); L(f"  {'all':40s}{len(V):5d}{100 * max(np.bincount(g)) / len(g):10.1f}" + "".join(f"{100 * np.mean([P[a][x['id']] == x['gold'] for x in V]):10.1f}" for a in arms))
for st in ("heldout", "no_entity"):
    q = [x for x in V if x["meta"]["entity_status"] == st]; g = np.array([x["gold"] for x in q]); L(f"  {'  of which ' + ('unseen entity' if st == 'heldout' else 'no named entity'):40s}{len(q):5d}{100 * max(np.bincount(g)) / len(g):10.1f}" + "".join(f"{100 * np.mean([P[a][x['id']] == x['gold'] for x in q]):10.1f}" for a in arms))
L("\nV2. Knowing when there is NO difference (UK Biobank test questions, unseen entities; truth is 'no clear difference' in 33% of them).")
U = [x for x in S if x["set"] in ("ukb_test_within", "ukb_test_cross")]; g = np.array([x["gold"] for x in U])
L(f"  {'':12s}{'true none found':>17s}{'none answers right':>20s}{'answers none':>14s}{'direction right':>17s}{'wrong side':>12s}")
for a in arms:
    p = np.array([P[a][x["id"]] for x in U]); rec = (p == 2)[g == 2].mean(); prec = (g == 2)[p == 2].mean() if (p == 2).any() else float("nan"); d = g != 2
    L(f"  {a:12s}{100 * rec:17.1f}{100 * prec:20.1f}{100 * (p == 2).mean():14.1f}{100 * (p == g)[d].mean():17.1f}{100 * ((p != g) & (p != 2))[d].mean():12.1f}")
L("\nV3. Same answer whichever order the two options are shown in (share of questions where the answer as shown equals the position-free answer).")
for name, sets in (("UK Biobank test", ("ukb_test_within", "ukb_test_cross")), ("MIMIC test", ("mimic_test_within", "mimic_test_cross")), ("RWE-Q v4", ("v4", "v4b"))):
    q = [x for x in S if x["set"] in sets and x["swap"]]; L(f"  {name:18s}" + "".join(f"{a} {100 * np.mean([P[a][x['id']] == PO[a][x['id']] for x in q]):5.1f}   " for a in arms))
open(HERE + "views.txt", "w").write("\n".join(lines))
