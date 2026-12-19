#!/usr/bin/env python3
"""General medical exams against the training entities (appendix of the post-training paper), 2026-12-17; nothing is typed by hand.
Sources (rwe_ukb_expansion_20261130/downstream/out/): b_bench_overlap.json (b10_bench_overlap.py: which exam questions name an entity of ours, accuracy before and
after training by group, letters chosen) and b_bench_answerable.json (b11_bench_answerable.py: what the last sentence asks, questions the effect tables could answer).
Both analyses are descriptive (string matching with a list of surface forms; no pre-registration). Writes generated/numbers_bench.tex (macros \\nbch*).
Every qualitative statement of the text is asserted here.   Usage: python3 scripts/pt2_bench.py"""
import json, os
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/acl2027_rwe_posttrain_v2/"; D = "/path/to/workspace/rwe_ukb_expansion_20261130/downstream/out/"
A = json.load(open(D + "b_bench_overlap.json")); B = json.load(open(D + "b_bench_answerable.json")); N = json.load(open(P + "generated/pt2.json")); M = {}
def sgn(v, nd=1): s = f"{abs(v):.{nd}f}"; return ("+" if round(v, nd) >= 0 else "$-$") + s
def put(k, v, nd=1, sign=False, intg=False): assert k not in M, k; M[k] = f"{int(round(v)):,}" if intg else sgn(v, nd) if sign else f"{v:.{nd}f}"
def put3(k, e): put(k, e[0], sign=True); put(k + "Lo", e[1], sign=True); put(k + "Hi", e[2], sign=True)
SETS = (("medqa", "MedQA"), ("medmcqa", "MedMCQA"), ("pubmedqa", "PubMedQA")); MAIN = "7B all designs"
put("TrainEntN", A["lexicon"]["training_entities"], intg=True); assert A["lexicon"]["training_entities"] == int(N["countEntTrainN"]), "the lexicon covers the training entities of the paper"
for s, tag in SETS:
    x = A["sets"][s]; m = x["models"][MAIN]
    put("N" + tag, x["n"], intg=True); put("ShareTrain" + tag, x["share"]["TRAIN"]); put("ShareNone" + tag, x["share"]["NONE"]); put("TrainN" + tag, m["TRAIN"]["n"], intg=True)
    for g, gt in (("TRAIN", "Train"), ("NONE", "None")):
        put(gt + "Before" + tag, m[g]["before"]); put(gt + "After" + tag, m[g]["after"]); put3(gt + "Gain" + tag, m[g]["change"])
    # the whole-benchmark numbers of this analysis are the ones the paper already reports (pt2_numbers.py, threeBaseSeven* / threeAlld*)
    assert abs(m["all"]["before"] - N["threeBaseSeven" + tag]) < 0.06 and abs(m["all"]["after"] - N["threeAlld" + tag]) < 0.06, tag
    assert m["TRAIN"]["change"][1] < 0, "text: no gain on questions that name a training entity (" + tag + ")"
    assert m["TRAIN minus NONE"][1] < 0, "text: questions that name a training entity do not gain more than questions that name nothing of ours (" + tag + ")"
cells = [(s, k, v["TRAIN"]["change"]) for s, _ in SETS for k, v in A["sets"][s]["models"].items()]
put("CellsN", len(cells), intg=True); put("ModelsN", len(A["sets"]["medqa"]["models"]), intg=True)
assert len(cells) == 15 and all(c[1] <= 0 for _, _, c in cells), "text: in no combination of model and benchmark does the interval lie above zero"
assert A["sets"]["medqa"]["share"]["TRAIN"] > 30 and A["sets"]["medmcqa"]["share"]["TRAIN"] < 15, "text: MedQA names the training entities often, MedMCQA rarely"
# ---- what the exams ask, and what the effect tables could answer
q = B["medqa"]; k = q["key among matched options"]
for a, t in (("diagnosis", "Diag"), ("management", "Mgmt"), ("mechanism", "Mech"), ("risk or association", "Risk")): put("Ask" + t, q["asks"][a])
put("AnsN", q["key_among_matched"], intg=True); put("AnsPct", 100 * q["key_among_matched"] / q["n"]); put("AnsTablePick", k["table_pick_is_key"]); put("AnsChance", k["chance"]); put("AnsBase", k["base7"])
assert k["n"] == q["key_among_matched"] and q["n"] == A["sets"]["medqa"]["n"] and B["medmcqa"]["key_among_matched"] == 0, "text: no MedMCQA question is answerable from the tables"
assert 100 * q["key_among_matched"] / q["n"] < 3 and k["base7"] > k["table_pick_is_key"] > k["chance"], "text: few answerable questions; the untrained model is already above the table's pick"
assert q["asks"]["diagnosis"] + q["asks"]["management"] > 40 and q["asks"]["risk or association"] < 6, "text: the exams ask mostly for diagnosis and management"
ex = [e for e in q["examples"] if e["id"] == "medqa|816"][0]      # the example of the text: hypertension in the stem, raloxifene, key pulmonary embolism, the table's pick is another option
assert ex["entity"] == "hypertension" and ex["opts"][ex["gold"]] == "Pulmonary embolism" and ex["gold_in"] and not ex["table_right"] and "raloxifene" in ex["stem"]
# ---- PubMedQA: answers move to the third option (order of the options: yes, no, maybe)
p = A["sets"]["pubmedqa"]["models"][MAIN]; lb, la, gb, ga = p["letters_before"], p["letters_after"], p["by_gold_before"], p["by_gold_after"]
put("PubYesBefore", lb[0]); put("PubYesAfter", la[0]); put("PubNoBefore", lb[1]); put("PubNoAfter", la[1]); put("PubMaybeBefore", lb[2]); put("PubMaybeAfter", la[2])
put("PubAccYesBefore", gb[0]); put("PubAccYesAfter", ga[0]); put("PubAccNoBefore", gb[1]); put("PubAccNoAfter", ga[1]); put("PubKeyMaybe", A["sets"]["pubmedqa"]["gold_letters"][2])
assert la[2] > 2 * lb[2] and la[1] < lb[1] - 5 and abs(ga[0] - gb[0]) < 1.5 and ga[1] < gb[1] - 10, "text: more 'maybe', fewer 'no'; right on 'yes' keys unchanged, on 'no' keys lower"
assert p["all"]["change"][2] < 0, "text: PubMedQA falls"
for s_ in ("medqa", "medmcqa"):
    c_ = A["sets"][s_]["models"][MAIN]["all"]["change"]; assert c_[1] < 0 < c_[2], "Limitations: MedQA and MedMCQA do not change detectably (" + s_ + ")"
open(P + "generated/numbers_bench.tex", "w").write("% generated by scripts/pt2_bench.py - do not edit\n" + "".join(f"\\newcommand{{\\nbch{k}}}{{{v}}}\n" for k, v in sorted(M.items())))
print(f"numbers_bench.tex: {len(M)} macros"); print({k: M[k] for k in ("ShareTrainMedQA", "ShareTrainMedMCQA", "ShareTrainPubMedQA", "TrainGainMedQA", "TrainGainPubMedQA", "AnsN", "AnsPct", "AnsTablePick", "AnsBase", "PubMaybeBefore", "PubMaybeAfter")})
