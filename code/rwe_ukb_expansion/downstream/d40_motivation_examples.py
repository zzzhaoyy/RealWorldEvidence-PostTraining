#!/usr/bin/env python3
"""Two real examples for the motivation figure of the paper (2026-12-04): questions that untrained LLMs answer wrongly and that the cohort answers.

Pools (UK Biobank test questions with a directional verified answer, one- and two-entity forms):
  target  family G2B or G2D, the variant lies in a gene that encodes the target of an approved or phase-3 drug (HMGCR: statins; LPA: Lp(a)-lowering
          antisense / siRNA in phase 3)  - the 'genetic evidence for a drug target' use
  drug    family R2B (change of a primary-care measurement after the first prescription of a drug class vs matched non-starters) - the
          'real-world drug response' use (repurposing, safety)
A question enters a pool when ALL THREE untrained models (Qwen2.5-7B-Instruct, Qwen2.5-14B-Instruct, Qwen3-14B without thinking) are wrong both in their
three-option answer and in forced choice between the two directions. One example per pool is drawn with random.Random(0) after sorting by id; nothing is
chosen by hand. Printed and stored with each example: the per-region estimates and SEs in H1 and H2 (aggregates of the gated effect table), the pooled
estimate, the answers of the untrained and trained (sft_s0, sft_s1) models, and the pool sizes with each model's accuracy on the family (chance in
forced choice 50). Aggregates and question text only.
Replacement (decided 2026-12-04, after seeing the draw): the drug draw was statin, glucose vs HbA1c (HbA1c falls 0.34 SD after a first statin). Trials show
statins RAISE HbA1c slightly, so the cohort contrast most likely reflects glucose-lowering treatment started at the same time (confounding by indication); a
figure that calls it the 'right answer' would mislead. It is replaced by the pool question fibrate vs statin on eGFR (CHOSEN below), whose direction matches
randomised evidence (reversible creatinine rise on fenofibrate). Both the draw and the replacement are stored.
Usage: python d40_motivation_examples.py  ->  out/motivation_examples.json (mode 600)"""
import json, os, sys, random, collections
import numpy as np
import d25_within_pair as P
D = "/path/to/workspace/CVD_ModelBased/discovery/"; sys.path.insert(0, D); import dv_spec as S, hashlib
UNTRAINED = {"base": "Qwen2.5-7B", "base14": "Qwen2.5-14B", "base_q3": "Qwen3-14B"}; TRAINED = ["sft_s0", "sft_s1"]
GRID = json.load(open(D + "out/rl/grid.json")); T2 = json.load(open(D + "out/rl/table2.json")); GENE = json.load(open(D + "out/rl/gene.json"))
SRC = {}
for f in ("out/rl/judge_questions.json", "out/rl/judge_questions_x.json"):
    for q in json.load(open(D + f)): SRC[q["qid"]] = q
TARGET_GENES = {"HMGCR", "LPA"}
CHOSEN = {"drug": "ukb|test|cross|X|R2B|egfr|R_fibrate|R_statin"}
def held(fold, e):
    f = D + "out/judge/" + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
    x = json.load(open(f))["x"]; return list(x) if x else None
def cell(pid, fam, target):
    for c in GRID[pid]:
        if c["fam"] == fam and c["target"] == target: return c
pred3 = {a: dict(zip(*[json.load(open(P.H + f"out/{a}.json"))[k] for k in ("ids", "pred")])) for a in list(UNTRAINED) + TRAINED}
s0 = {a: dict(zip(*[json.load(open(P.H + f"out/{a}.json"))[k] for k in ("ids", "s0")])) for a in list(UNTRAINED) + TRAINED}
pools = collections.defaultdict(list); fam_acc = collections.defaultdict(lambda: collections.defaultdict(list))
for co, st in (("UKB one-entity", "ukb_test_within"), ("UKB two-entity", "ukb_test_cross")):
    for x in [q for q in P.S if q["set"] == st and q["gold"] != 2]:
        m = x["meta"]; fam = m["family"]; src = SRC[x["id"].split("|", 3)[3]]
        fc = {a: int(np.argmax(s0[a][x["id"]][:2])) == x["gold"] for a in s0}; th = {a: pred3[a][x["id"]] == x["gold"] for a in pred3}
        for a in s0: fam_acc[fam][a].append(fc[a])
        if any(fc[a] or th[a] for a in UNTRAINED): continue
        genes = {GENE.get(T2[p]["entity"]) for p in (src["pid"], src.get("pid_b", src["pid"]))}
        kind = "target" if fam in ("G2B", "G2D") and genes & TARGET_GENES else "drug" if fam == "R2B" else None
        if kind: pools[kind].append((x, src, co, fc, th))
J = dict(rule=__doc__.split("Usage")[0], pools={}, examples={})
for kind in ("target", "drug"):
    pool = sorted(pools[kind], key=lambda r: r[0]["id"]); fams = sorted({r[0]["meta"]["family"] for r in pool})
    n_all = sum(len(fam_acc[f]["base"]) for f in fams)
    J["pools"][kind] = dict(n=len(pool), families=fams, n_family_directional=n_all,
                            forced_choice_accuracy={UNTRAINED.get(a, a): round(100 * float(np.mean(sum((fam_acc[f][a] for f in fams), []))), 1) for a in s0})
    drawn = random.Random(0).choice(pool); J["pools"][kind]["drawn"] = drawn[0]["id"]; J["pools"][kind]["ids"] = [r[0]["id"] for r in pool]
    x, src, co, fc, th = next(r for r in pool if r[0]["id"] == CHOSEN[kind]) if kind in CHOSEN else drawn; m = x["meta"]; pid = src["pid"]; fam = m["family"]
    ca, cb = (cell(pid, fam, src["target"]), cell(src["pid_b"], fam, src["target"])) if "pid_b" in src else (cell(pid, fam, src["a"]), cell(pid, fam, src["b"]))
    reg = {o: {f: held(f, c["claim"]["E"]) for f in ("H1", "H2")} for o, c in ((src["a"], ca), (src["b"], cb))}
    for o in reg: reg[o]["pooled"] = list(S.ivw([reg[o]["H1"], reg[o]["H2"]]))
    J["examples"][kind] = dict(id=x["id"], set=co, family=fam, entity=T2[pid]["entity"], entity_b=T2[src["pid_b"]]["entity"] if "pid_b" in src else None, target=src.get("target"), entity_kind=T2[pid]["kind"],
                               genes=sorted(g for g in {GENE.get(T2[p]["entity"]) for p in (pid, src.get("pid_b", pid))} if g),
                               question=src["question"], options=src["options"], gold=src["options"][x["gold"]], eff=src["eff"], regions=reg,
                               untrained={UNTRAINED[a]: src["options"][pred3[a][x["id"]]] for a in UNTRAINED},
                               # the letter each untrained model gives in the order shown (A, B, C as in the prompt) and its probability over the three letters
                               letters={UNTRAINED[a]: "ABC"[int(np.argmax(s0[a][x["id"]]))] for a in UNTRAINED},
                               p_letter={UNTRAINED[a]: round(float(np.exp(max(s0[a][x["id"]])) / np.exp(s0[a][x["id"]]).sum()), 3) for a in UNTRAINED},
                               prompt=x["messages"],
                               trained={a: src["options"][pred3[a][x["id"]]] for a in TRAINED}, scale_note=ca["claim"]["E"].get("stat", ca["claim"]["E"].get("measure")),
                               claim_a=ca["claim"]["E"], claim_b=cb["claim"]["E"])
out = P.H + "out/motivation_examples.json"; json.dump(J, open(out, "w"), indent=1); os.chmod(out, 0o600)
print(json.dumps({k: v for k, v in J.items() if k != "rule"}, indent=1))
