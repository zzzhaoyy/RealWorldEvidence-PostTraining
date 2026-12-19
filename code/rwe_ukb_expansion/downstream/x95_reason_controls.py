#!/usr/bin/env python3
"""Written reasoning against a control trained on the SAME questions (audit 2026-12-12, items T4 / T5). No model, no data access: reads stored scores.

What the earlier comparison mixed. The reasoning model (reason/sft_r: 2,263 questions whose self-written passage ended in the right answer, 2 epochs, 142 steps)
was set beside the main letter model (9,592 questions, 600 steps). Questions, answer mix and steps differed as well as the written passage.
The control here: letter answers only on the same 2,263 questions, the same epochs, batch size, learning rate and maximum length (reason/ans2263_s0, _s1).

Scores, on the questions of the reasoning evaluation (reason/out/sft_r_l400.json) whose cohort answer is directional:
  fc2   forced choice between the two named options, option scores summed over both orders of the two options (the reasoning evaluation used both orders)
  fc1   the same from the asked order only (the letter model's usual score in the paper)
Arms: reason (one run), ansonly (mean of 2 seeds), main letter model (mean of sft_s0 / sft_s1, both-order evaluations *_dual), untrained (both prompts).
Differences resample related-entity clusters (a question is weighted by the product of the multiplicities of its distinct clusters; 4,000 draws; seeds averaged,
not resampled). The script prints nothing until both control runs have been evaluated.   python x95_reason_controls.py [--status]  ->  out/reason_controls.json"""
import json, os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; RZ = H + "../reason/out/"
NEED = {"ans2263_s0": H + "out/ans2263_s0.json", "ans2263_s1": H + "out/ans2263_s1.json", "sft_s0_dual": H + "out/sft_s0_dual.json", "sft_s1_dual": H + "out/sft_s1_dual.json",
        "base_dual": H + "out/base_dual.json", "reason": RZ + "sft_r_l400.json", "reason_base": RZ + "base_l400.json"}
have = {k: os.path.exists(v) for k, v in NEED.items()}; print("inputs:", have)
if "--status" in sys.argv or not all(have.values()): raise SystemExit
S = json.load(open(H + "suite.json")); ID = {x["id"]: x for x in S}
def clusters(x):
    m = x["meta"]; c = list(m["clusters"]) if x["set"].startswith("mimic") else [m["cluster"]] + ([m["cluster_b"]] if "cluster_b" in m else [])
    return list(dict.fromkeys(c))
def boot(ids, v, B=4000, seed=0):
    cl = [clusters(ID[i]) for i in ids]; names = sorted({c for cs in cl for c in cs}); ix = {c: k for k, c in enumerate(names)}; rng = np.random.default_rng(seed); M = np.zeros((len(v), len(names)), bool)
    for r, cs in enumerate(cl): M[r, [ix[c] for c in cs]] = True
    out = []
    for _ in range(B):
        m = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)).astype(float); w = np.prod(np.where(M, m[None, :], 1.0), 1)
        if w.sum() > 0: out.append(float((w * v).sum() / w.sum()))
    return [round(float(v.mean()), 2), round(float(np.percentile(out, 2.5)), 2), round(float(np.percentile(out, 97.5)), 2)]
def letter(name):
    d = json.load(open(NEED[name])); s0 = dict(zip(d["ids"], d["s0"])); s1 = d.get("s1", {})
    return {i: (np.array(s0[i][:2]), np.array(s0[i][:2]) + np.array(s1[i][:2]) if i in s1 else None) for i in s0}
def written(name):
    d = json.load(open(NEED[name])); assert d["swap"], name
    return {i: (np.array(a[:2]), np.array(b[:2])) for i, a, b in zip(d["ids"], d["s0"], d["score"])}
A = {"reason": [written("reason")], "reason_untrained": [written("reason_base")], "ansonly": [letter("ans2263_s0"), letter("ans2263_s1")],
     "main": [letter("sft_s0_dual"), letter("sft_s1_dual")], "untrained": [letter("base_dual")]}
RID = json.load(open(NEED["reason"]))["ids"]; J = dict(rule="clusters resampled, 4,000 draws, seeds averaged", training=dict(reason=json.load(open(H + "../reason/sft_r/status.json"))["configuration"]), sets={})
for nm in ("ans2263_s0", "ans2263_s1"):
    st = json.load(open(H + f"../reason/{nm}/status.json")); J["training"][nm] = dict(st["configuration"], global_step=st.get("global_step"))
for st in ("ukb_test_within", "ukb_test_cross", "mimic_test_within", "mimic_test_cross"):
    q = [i for i in RID if i in ID and ID[i]["set"] == st and ID[i]["gold"] != 2]; g = np.array([ID[i]["gold"] for i in q]); out = dict(n=len(q), clusters=len({c for i in q for c in clusters(ID[i])}))
    for k, kind in ((0, "fc1"), (1, "fc2")):
        ok = {}
        for a, runs in A.items():
            assert all(r[i][k] is not None for r in runs for i in q), (a, st, kind, "a question lacks the score of the second order")
            ok[a] = np.mean([[100.0 * (int(np.argmax(r[i][k])) == gi) for i, gi in zip(q, g)] for r in runs], 0)
        out[kind] = dict(score={a: round(float(v.mean()), 2) for a, v in ok.items()},
                         diff={f"{a}-{b}": boot(q, ok[a] - ok[b]) for a, b in (("reason", "ansonly"), ("ansonly", "main"), ("reason", "main"), ("ansonly", "untrained"), ("reason", "reason_untrained"))})
    J["sets"][st] = out
json.dump(J, open(H + "out/reason_controls.json", "w"), indent=1); os.chmod(H + "out/reason_controls.json", 0o600)
for st, o in J["sets"].items():
    print(f"{st:18s} n {o['n']:4d} clusters {o['clusters']:3d} | both orders: " + "  ".join(f"{a} {v:5.1f}" for a, v in o["fc2"]["score"].items()))
    print(" " * 19 + "  ".join(f"{k} {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]" for k, d in o["fc2"]["diff"].items()))
