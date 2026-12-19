#!/usr/bin/env python3
"""Could the cohort's effect table answer a benchmark question at all? (2026-12-17; descriptive.) Uses the lexicon of b10_bench_overlap.py.
1 What the benchmark asks: the last sentence of the stem, by keyword rule (first match wins): management | diagnosis | mechanism | risk or association | other.
2 Table-answerable: the stem names one of our conditions E and at least two OPTIONS each name a condition T for which the cohort has an estimated rate ratio E -> new T
  (family C2D). The table's pick is the option with the highest rate ratio. Reported: how many such questions, how often the table's pick is the key, model accuracy on them.
Output: out/b_bench_answerable.json. Usage: python b11_bench_answerable.py"""
import json, os, re, sys, collections, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.argv = sys.argv[:1]
src = open(H + "b10_bench_overlap.py").read(); ns = {"__file__": H + "b10_bench_overlap.py"}; exec(src[:src.index("TAG = {x[")], ns)      # lexicon, matchers and tables only
M, ENT, G, T2, S, base = ns["M"], ns["ENT"], ns["G"], ns["T2"], ns["S"], ns["base"]
KIND = (("management", r"next step|management|treatment|therap|pharmacotherapy|intervention|administer|prescrib|drug of choice|treated with|initial step"), ("diagnosis", r"diagnos|most likely (cause|explanation|etiology)|most likely has|condition is"),
        ("mechanism", r"mechanism|mode of action|action of|pathophysiolog|pathogenesis|explains|responsible for|due to|caused by|inhibit|mutation|enzyme|receptor"), ("risk or association", r"risk|complication|associated with|predispos|likely to develop|prognos|most common"))
def kind(stem):
    q = re.split(r"(?<=[.?!])\s+", stem.strip())[-1]
    for k, p in KIND:
        if re.search(p, q, re.I): return k
    return "other"
EFF = {(T2[p]["entity"], base(c["target"])): c["d"] for p in G for c in G[p] if c["fam"] == "C2D"}; CONDT = {t for _, t in EFF} - {"death", "mace", "any_cancer", "tobacco_use_disorder"}
def load(a): d = json.load(open(H + f"out/{a}.json")); return dict(zip(d["ids"], d["pred"]))
P = {a: load(a) for a in ("base", "sft_alld", "sft_s0", "sft_s1", "base14", "sft14", "base_q3", "sft_q3")}; OUT = {}
for s in ("medqa", "medmcqa"):
    X = [x for x in S if x["set"] == s]; kc = collections.Counter(); rows = []
    for x in X:
        u = x["messages"][1]["content"]; stem, rest = u.split("\n\nOptions:\n", 1); opts = [l[3:] for l in rest.split("\n\n")[0].split("\n")]; k = kind(stem); kc[k] += 1
        es = [e for e in ENT if ENT[e][2] == "cond" and M[e](stem)]; ot = [[t for t in CONDT if M[t](o)] for o in opts]
        best = None
        for e in es:
            sc = {i: max(EFF[(e, t)] for t in ts if (e, t) in EFF) for i, ts in enumerate(ot) if any((e, t) in EFF and t != e for t in ts)}
            if len(sc) >= 2 and (best is None or len(sc) > len(best[1])): best = (e, sc)
        if best: rows.append(dict(id=x["id"], kind=k, entity=best[0], train=ENT[best[0]][1] == "train", n_matched=len(best[1]), gold_in=x["gold"] in best[1], table_right=max(best[1], key=best[1].get) == x["gold"], gold=x["gold"], stem=stem[-260:], opts=opts))
    def acc(R, a, b=None): v = [100. * (P[a][r["id"]] == r["gold"]) for r in R]; return round(float(np.mean(v)), 1) if R else None
    R = rows; Rg = [r for r in R if r["gold_in"]]; Rr = [r for r in Rg if r["kind"] == "risk or association"]
    o = dict(n=len(X), asks={k: round(100 * v / len(X), 1) for k, v in kc.most_common()}, table_answerable=len(R), key_among_matched=len(Rg), key_among_matched_risk_wording=len(Rr), with_training_entity=sum(r["train"] for r in Rg))
    for nm, RR in (("key among matched options", Rg), ("of these, risk wording", Rr)):
        if RR: o[nm] = dict(n=len(RR), table_pick_is_key=round(100 * float(np.mean([r["table_right"] for r in RR])), 1), chance=round(100 * float(np.mean([1 / r["n_matched"] for r in RR])), 1),
                            base7=acc(RR, "base"), trained7_all_designs=acc(RR, "sft_alld"), trained7_comparisons=round((acc(RR, "sft_s0") + acc(RR, "sft_s1")) / 2, 1), base14=acc(RR, "base14"), trained14=acc(RR, "sft14"), baseq3=acc(RR, "base_q3"), trainedq3=acc(RR, "sft_q3"))
    OUT[s] = dict(o, examples=Rr[:6] + [r for r in Rg if r not in Rr][:3]); print(s, json.dumps(o))
json.dump(OUT, open(H + "out/b_bench_answerable.json", "w"), indent=1)
for s in OUT:
    for r in OUT[s]["examples"][:5]: print(f"\n[{s} {r['id']} | {r['kind']} | entity {r['entity']} | table right {r['table_right']} | key {'ABCD'[r['gold']]}] ...{r['stem'][-200:]} || " + " / ".join(r["opts"]))
