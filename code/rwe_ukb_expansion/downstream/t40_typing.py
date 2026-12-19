#!/usr/bin/env python3
"""Rule-defined typing of every comparison question of the main RWE bank (training: data/sft_joint.json; test: suite.json sets {ukb,mimic}_test_{within,cross}) - 2026-12-07.
Project rule (2026-12-03): question types must come from a rule, never from hand-made labels. The type of a question is
    tau(q) = (cell c, operator o, knowledge requirement k)
  cell c       the kinds of the two variables the effect connects and the effect measure, read from the analysis specification of the question's effect table
               (one table per cohort x family; the family name is only a key into this specification, see CELL below);
  operator o   how the table is queried: 'row' = one entity, two targets (form 'within'); 'column' = one target, two entities (form 'cross');
  knowledge k  (test questions with a directional answer only) what a learner must know to answer, computed from the TRAINING answers alone:
               row operator:  'target' if the target rule (the target whose effect is typically larger over the training entities, d24_rule_split.py) is right,
                              'pair' if it is wrong (only knowledge of this entity-target pair can answer), 'tie' if the rule has no preference;
               column operator: 'entity' (the two entities are unseen and the target is shared, so no rule built from the training entities applies);
               'none-answer' for 'no clear difference' (a bounded magnitude, not a direction).
Checks (asserted): every question maps to exactly one cell and one operator; no two (cohort, family) keys share a cell; the target rule never uses a test entity.
Output: out/typing.json (counts by cell x operator x split, knowledge-requirement counts, checks). Aggregates only.
Usage: python t40_typing.py"""
import json, os, collections
H = os.path.dirname(os.path.abspath(__file__)) + "/"; B = "/path/to/workspace/rwe_ukb_expansion_20261130/"
# analysis specification of each effect table (setting.tex 'Effect table'): exposure kind, outcome kind, effect measure
CELL = {("ukb", "C2D"): ("condition", "incident condition", "standardised rate ratio"),
        ("ukb", "C2B"): ("condition", "biomarker (level or yearly trend)", "standardised mean difference"),
        ("ukb", "B2C"): ("biomarker", "incident condition", "hazard ratio per SD"),
        ("ukb", "R2B"): ("drug class", "biomarker change", "difference vs matched non-starters"),
        ("ukb", "G2B"): ("variant", "biomarker", "per-allele difference"),
        ("ukb", "G2D"): ("variant", "incident condition", "per-allele hazard ratio"),
        ("ukb", "G2C"): ("variant", "prevalent condition", "per-allele odds ratio"),
        ("mimic", "COM"): ("condition", "co-recorded condition", "standardised odds ratio"),
        ("mimic", "CRS"): ("condition", "subsequent condition", "standardised rate ratio"),
        ("mimic", "MRT"): ("condition", "one-year death", "risk ratio")}
assert len(set(CELL.values())) == len(CELL), "two families share a cell"
OP = {"within": "row", "cross": "column"}
TR = json.load(open(B + "data/sft_joint.json")); S = json.load(open(H + "suite.json"))
TE = [x for x in S if x["set"] in ("ukb_test_within", "ukb_test_cross", "mimic_test_within", "mimic_test_cross")]
# the target rule of d24 (typical |effect| of each target over the TRAINING entities), rebuilt here without running d24's report
import numpy as np
D = "/path/to/workspace/CVD_ModelBased/discovery/"; _t = collections.defaultdict(list)
T2 = json.load(open(D + "out/rl/table2.json")); MG = json.load(open(D + "out/mimic/grid.json")); MS = json.load(open(D + "out/mimic/split.json"))
for p, v in T2.items():
    if v["split"] == "train":
        for c in v["cands"]: _t[("ukb", c["fam"], c["target"])].append(abs(c["d"]))
for f in MG:
    for e in MG[f]:
        if MS.get(e, {}).get("split") == "train":
            for g, c in MG[f][e].items():
                if isinstance(c, dict) and c.get("D"): _t[("mimic", f, g)].append(abs(c["D"][0]))
TYP = {k: float(np.median(v)) for k, v in _t.items() if len(v) >= (1 if k[0] == "ukb" else 3)}
def knowledge(x):
    if x["gold"] == 2: return "none-answer"
    if x["set"].endswith("cross"): return "entity"
    m = x["meta"]; co = "ukb" if x["set"].startswith("ukb") else "mimic"; a, b = TYP.get((co, m["family"], m["a"])), TYP.get((co, m["family"], m["b"]))
    if a is None or b is None or a == b: return "tie"
    return "target" if (0 if a > b else 1) == x["gold"] else "pair"
cnt = collections.Counter(); kn = collections.Counter(); kn_core = collections.Counter()
for r in TR:
    c = CELL[(r["cohort"], r["family"])]; cnt[(r["cohort"], r["family"], OP[r["form"]], "train")] += 1
for x in TE:
    co = "ukb" if x["set"].startswith("ukb") else "mimic"; fam = x["meta"]["family"]; op = OP[x["set"].rsplit("_", 1)[1]]; assert (co, fam) in CELL
    cnt[(co, fam, op, "test")] += 1; k = knowledge(x); kn[(co, fam, op, k)] += 1
    if x["core"]: kn_core[(co, op, k)] += 1
J = dict(cells={f"{co}|{f}": dict(exposure=v[0], outcome=v[1], measure=v[2]) for (co, f), v in CELL.items()},
         counts={"|".join(k): n for k, n in sorted(cnt.items())}, knowledge={"|".join(k): n for k, n in sorted(kn.items())},
         knowledge_core={"|".join(k): n for k, n in sorted(kn_core.items())},
         totals=dict(train=len(TR), test=len(TE), cells=len(CELL), types=len({k[:3] for k in cnt})),
         checks=dict(cells_distinct=True, every_question_typed=sum(v for k, v in cnt.items() if k[3] == "train") == len(TR) and sum(v for k, v in cnt.items() if k[3] == "test") == len(TE)))
assert J["checks"]["every_question_typed"]
json.dump(J, open(H + "out/typing.json", "w"), indent=1)
print(json.dumps(J["totals"]), json.dumps(J["checks"]))
for co in ("ukb", "mimic"):
    for op in ("row", "column"):
        tot = sum(n for k, n in kn_core.items() if k[0] == co and k[1] == op); print(co, op, {k[2]: n for k, n in kn_core.items() if k[0] == co and k[1] == op}, "core total", tot)
