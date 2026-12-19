#!/usr/bin/env python3
"""Why does CPT help so little? Part 2b: the same SFT questions, but every answer taken from the discovery fold D alone (the evidence that the CPT corpus
is written from), with the rule an analyst without held-out data would use (dv_spec.oracle_D: a direction when the difference is at least the margin and
significant at 95% in D, otherwise 'no clear difference'). Together with a20 this gives a 2 x 2: {plain text, question-answer} x {fold-D answers, verified answers}.
  X3b  cpt_compare_D.json   plain text, fold-D answers
  X7   sft_D.json           question-answer SFT, fold-D answers
No patient data (UKB: effect grid of region D; MIMIC: the oracle_D field of the questions). Usage: python a21_build_dlabel_data.py"""
import json, os, sys, ast, re, collections
sys.path.insert(0, "/path/to/workspace/CVD_ModelBased/discovery"); import dv_spec as S
sys.path.insert(0, "/path/to/workspace/CVD_ModelBased/discovery/mimic"); import menv as E
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; OUT = B + "cpt_focus_v1/why_cpt/data/"
SJ = json.load(open(B + "data/sft_joint.json")); G = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/grid.json"))
cell = {(pid, c["fam"], c["target"]): c for pid, cs in G.items() for c in cs}
MQ = {q["qid"]: q for q in E.questions()}
T2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json")); pid_of = {}
for p, x in T2.items(): pid_of.setdefault(x["entity"], p)
def d_label(q):
    if q["cohort"] == "mimic": return MQ[q["qid"]]["oracle_D"]
    parts = q["qid"].split("|")
    if parts[0] == "X":                                   # cross: X|fam|target|pa|pb
        fam, t, pa, pb = parts[1], parts[2], parts[3], parts[4]; ca, cb = cell.get((pa, fam, t)), cell.get((pb, fam, t))
    else:                                                 # within: pid|fam|a|b
        pid, fam, a, b = parts; ca, cb = cell.get((pid, fam, a)), cell.get((pid, fam, b))
    if not ca or not cb: return None
    claim = dict(form="contrast", A=ca["claim"]["E"], B=cb["claim"]["E"])
    return S.oracle_D(claim, [(ca["d"], ca["se"]), (cb["d"], cb["se"])])[0]
def opts(q): return [t for _, t in re.findall(r"^([ABC])\. (.*)$", q["messages"][1]["content"], re.M)]
def stem(q): return q["messages"][1]["content"].split("\n\nOptions:")[0].strip()
X3b, X7, tab = [], [], collections.Counter()
for q in SJ:
    g = d_label(q)
    if g is None: tab["no fold-D estimate"] += 1; continue
    tab[(q["cohort"], "same as verified" if g == q["gold"] else "differs")] += 1; o = opts(q)
    ans = (f"Answer: {o[g]}. It is further from no effect than {o[1 - g]}." if g in (0, 1) else f"Answer: neither. There is no clear difference between {o[0]} and {o[1]}.")
    X3b.append(dict(id=q["id"], cohort=q["cohort"], family=q["family"], fold="D", label_source="fold D, dv_spec.oracle_D", text=stem(q) + " " + ans))
    x = json.loads(json.dumps(q)); x["gold"] = int(g); x["label_source"] = "fold D, dv_spec.oracle_D"; x["messages"][-1] = {"role": "assistant", "content": "ABC"[g]}; X7.append(x)
json.dump(X3b, open(OUT + "cpt_compare_D.json", "w")); json.dump(X7, open(OUT + "sft_D.json", "w"))
print("questions with a fold-D answer:", len(X7), "| agreement with the verified answer:", dict(tab))
print("fold-D answer shares:", collections.Counter((x["cohort"], "ABC"[x["gold"]]) for x in X7), "| verified:", collections.Counter((q["cohort"], "ABC"[q["gold"]]) for q in SJ))
