#!/usr/bin/env python3
"""Why does CPT help so little? Part 2: training data for two ablations, both built from the SFT questions (data/sft_joint.json, training entities only). No patient data.
  X1  sft_labelshuffle.json   the same 9,592 questions, but the answers are permuted at random within each (cohort, family, form) group. The share of
                              A / B / 'no clear difference' answers per group is unchanged; which question gets which answer is destroyed.
                              Whatever SFT still gains with these labels is answer format and answer-share calibration, not knowledge.
  X3  cpt_compare.json        the same questions and the same (verified) answers, written as plain text for continued pre-training: the question stem
                              followed by the answer in words ("X: it is further from no effect than Y." / "Neither: no clear difference between X and Y.").
                              No chat template, no option letters, loss on every token. Same content as SFT, different form.
Usage: python a20_build_ablation_data.py  ->  why_cpt/data/{sft_labelshuffle.json, cpt_compare.json}"""
import json, os, random, collections, re
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; OUT = B + "cpt_focus_v1/why_cpt/data/"; os.makedirs(OUT, exist_ok=True)
S = json.load(open(B + "data/sft_joint.json")); rnd = random.Random(20261130)
# ---------- X1
grp = collections.defaultdict(list)
for i, q in enumerate(S): grp[(q["cohort"], q["family"], q["form"])].append(i)
new = [None] * len(S)
for k, ix in grp.items():
    golds = [S[i]["gold"] for i in ix]; rnd.shuffle(golds)
    for i, g in zip(ix, golds): new[i] = g
X1 = []
for q, g in zip(S, new):
    x = json.loads(json.dumps(q)); x["gold"] = g; x["label_source"] = "shuffled within (cohort, family, form)"; x["messages"][-1] = {"role": "assistant", "content": "ABC"[g]}; X1.append(x)
json.dump(X1, open(OUT + "sft_labelshuffle.json", "w"))
print("X1 label-shuffled SFT:", len(X1), "| labels kept", sum(a["gold"] == b["gold"] for a, b in zip(S, X1)), f"({100 * sum(a['gold'] == b['gold'] for a, b in zip(S, X1)) / len(S):.1f}%, chance agreement)")
# ---------- X3
def opts(q):
    m = re.findall(r"^([ABC])\. (.*)$", q["messages"][1]["content"], re.M); return [t for _, t in m]
def stem(q): return q["messages"][1]["content"].split("\n\nOptions:")[0].strip()
X3 = []
for q in S:
    o = opts(q); g = q["gold"]; a, b = o[0], o[1]
    ans = (f"Answer: {o[g]}. It is further from no effect than {o[1 - g]}." if g in (0, 1) else f"Answer: neither. There is no clear difference between {a} and {b}.")
    X3.append(dict(id=q["id"], cohort=q["cohort"], family=q["family"], text=stem(q) + " " + ans))
json.dump(X3, open(OUT + "cpt_compare.json", "w"))
print("X3 comparison text:", len(X3)); [print("  ", x["text"][:400]) for x in X3[:3]]
