#!/usr/bin/env python3
"""Why does general medical QA (MedQA, MedMCQA, PubMedQA) drop after some trainings? (2026-12-03, question about inj_mixC: 55.1 / 49.3 / 73.8 vs untrained 60.3 / 56.6 / 80.4.)
Reads the letter scores already saved by d10_eval.py (out/<run>.json, printed option order; these sets have no swapped copy). Per run and set:
  acc           accuracy as scored in the suite (argmax of the letter scores)
  letters       share of answers per letter (the gold shares are printed on the first line): a model that drifted towards one letter shows it here
  C-shift       mean log-probability of 'C' minus the mean of the other letters, relative to the untrained model (a habit from training answers 'C' = 'no clear difference')
  calibrated    accuracy after removing each run's own letter preference: the mean score of every letter over the set is subtracted before the argmax
                (contextual calibration). If the drop disappears here, the run lost no medical knowledge, only shifted its letter prior.
  lost / gained share of items the untrained model got right and the run gets wrong / the reverse
  margin        mean log-prob of the untrained model's chosen letter minus the best other letter, on the items both get right (confidence)
Usage: python d35_general_qa.py [runs]  ->  out/general_qa.txt"""
import json, sys, os, collections, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"
RUNS = sys.argv[1:] or ["base", "sft_s0", "F3_chat_all", "inj_mixP", "inj_mixC", "inj_seqP", "sft_INV", "sft_W50", "aou_sft_s1"]
S = json.load(open(H + "suite.json")); SETS = ("medqa", "medmcqa", "pubmedqa"); X = {s: [x for x in S if x["set"] == s] for s in SETS}
def load(r):
    d = json.load(open(H + f"out/{r}.json")); return dict(zip(d["ids"], d["s0"]))
L = []; base = load("base")
for st in SETS:
    Q = X[st]; k = Q[0]["n_opt"]; gold = np.array([x["gold"] for x in Q]); LET = "ABCD"[:k]
    L.append(f"\n{st}: {len(Q)} items, {k} options; gold shares " + " ".join(f"{LET[j]} {100 * np.mean(gold == j):.0f}" for j in range(k)))
    L.append(f"  {'run':14s} {'acc':>5s} {'calibr.':>7s}  answer shares {'':10s} {'C-shift':>7s} {'lost':>5s} {'gained':>6s}")
    B = np.array([base[x["id"]][:k] for x in Q]); bright = B.argmax(1) == gold; bshift = B[:, 2].mean() - np.delete(B, 2, 1).mean()
    for r in RUNS:
        if not os.path.exists(H + f"out/{r}.json"): continue
        R = load(r)
        if not all(x["id"] in R for x in Q): continue
        M = np.array([R[x["id"]][:k] for x in Q]); p = M.argmax(1); acc = 100 * np.mean(p == gold)
        cal = 100 * np.mean((M - M.mean(0)).argmax(1) == gold); sh = " ".join(f"{LET[j]} {100 * np.mean(p == j):3.0f}" for j in range(k))
        cs = (M[:, 2].mean() - np.delete(M, 2, 1).mean()) - bshift; right = p == gold
        L.append(f"  {r:14s} {acc:5.1f} {cal:7.1f}  {sh:24s} {cs:+7.2f} {100 * np.mean(bright & ~right):5.1f} {100 * np.mean(~bright & right):6.1f}")
open(H + "out/general_qa.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
