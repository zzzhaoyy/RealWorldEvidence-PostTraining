#!/usr/bin/env python3
"""Three questions for the motivation figure of the post-training paper, 2026-12-18 (request: the motivation is that drug discovery, clinical trial design and
diagnosis need cohort-specific answers, i.e. questions that name a group of people; show such questions, the ones the paper trains and tests on, in Figure 1).

Source: the effect-modification test questions of UK Biobank (set 'sub_test' of suite.json, 587 questions about entities never used in training: in which of
two groups of people is an effect stronger, or is there no clear difference). Nothing is estimated here: the per-group estimates are the gated aggregates that
the bank's judge already wrote for the two held-out regions (discovery/out/judge/H1, H2), read as in d49_em_apoe_smoking.py.

What a question is used for is a fixed map from its effect family (USE below), not a judgement per question.
POOL (rule): a test question enters the pool of its use when
  (a) all three untrained open models answer it wrongly, in the asked order and position-free (out/base.json, base14.json, base_q3.json), and
  (b) both post-trained runs of the paper's group-question arm answer it correctly (out/div_F_WXS.json, div_F_WXS_s1.json),
so the figure does not motivate a question the method leaves unanswered. The frontier answers (Sonnet, Haiku, both option orders, d45) are reported as they are.
PICK: one question per use, named below (PICKS), chosen from the pool for its clinical meaning; the script asserts that each is in its pool and prints the pool
sizes. All of Us: the same contrast from the export of 2026-12-10 (p1/em_contrasts_subgroup.json, generated and judged inside the Workbench), when it exists.

Also written: the general result for the strip of the figure (three-option accuracy of the five models on all 587 questions, the best fixed answer).
Output: out/context_examples.json (mode 600; aggregates and question text only).   Usage: python d60_context_examples.py"""
import json, os, sys, hashlib, collections
H = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"
sys.path.insert(0, D); sys.path.insert(0, D + "subgroup"); sys.path.insert(0, D + "kgx"); import dv_spec as S
USE = {"G2D": "Drug discovery", "G2C": "Drug discovery", "G2B": "Drug discovery", "R2B": "Drug discovery",   # a variant in a drug-target gene, or a drug class, against a disease or a measurement
       "C2D": "Trial design",                                                                                # how much more often an endpoint follows a condition: who to enrol
       "B2C": "Diagnosis", "C2B": "Diagnosis"}                                                               # which measurement signals a diagnosis
PICKS = {"Drug discovery": "G_rs10455872|G2D|myocardial_infarction|diabetes", "Trial design": "C_angina|C2D|mace|age", "Diagnosis": "C_ischaemic_heart_disease|B2C|hdl|obesity"}
OPEN = {"Qwen2.5-7B": "base", "Qwen2.5-14B": "base14", "Qwen3-14B": "base_q3"}; FRONT = {"Claude Sonnet 5.5": "claude-sonnet-5-5", "Claude Haiku 5.5": "claude-haiku-5-5"}; TRAINED = ["div_F_WXS", "div_F_WXS_s1"]
Q = {q["qid"]: q for q in json.load(open(D + "out/subgroup/questions.json"))}; G = json.load(open(D + "out/subgroup/grid.json"))
SUB = [x for x in json.load(open(H + "suite.json")) if x["set"] == "sub_test" and x["core"]]; assert len(SUB) == 587
R = {}
for r in list(OPEN.values()) + TRAINED:
    d = json.load(open(H + f"out/{r}.json")); R[r] = {i: (p, po) for i, p, po in zip(d["ids"], d["pred"], d["pred_orig"])}
F = collections.defaultdict(dict)
for f in ("out/frontier_calls.jsonl", "out/frontier_sub_calls.jsonl"):          # the two caches d45_frontier_subgroup_full.py reads (identical prompt and models)
    for l in open(H + f):
        r = json.loads(l)
        if r["id"].startswith("sub|") and r.get("letter") in ("A", "B", "C") and not r.get("error"):
            k = "ABC".index(r["letter"]); F[r["id"]][(r["model"], r["order"])] = k if r["order"] == 0 else [1, 0, 2][k]      # the swapped order mapped back to the printed positions
def in_pool(x): return all(R[r][x["id"]][0] != x["gold"] and R[r][x["id"]][1] != x["gold"] for r in OPEN.values()) and all(R[r][x["id"]][0] == x["gold"] for r in TRAINED)
pool = collections.defaultdict(list)
for x in SUB:
    q = Q[x["id"][4:]]; assert q["gold"] == x["gold"] and q["split"] == "test"
    if in_pool(x): pool[USE[q["fam"]]].append(x["id"][4:])
def held(fold, e): return tuple(json.load(open(D + "out/judge/" + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"))["x"])
AOU = json.load(open("/path/to/workspace/CVD_ModelBased/allofus/import_20261210/aou_two_papers_export/p1/em_contrasts_subgroup.json"))
out = dict(pool={u: len(v) for u, v in pool.items()}, rule=__doc__.split("POOL (rule):")[1].split("PICK:")[0].strip(), examples={})
for use, qid in PICKS.items():
    q = Q[qid]; x = next(y for y in SUB if y["id"] == "sub|" + qid); assert qid in pool[use], (use, qid); o = q["options"]; pid, fam, t, mod = qid.split("|")
    c = next(c for c in G[pid] if c["fam"] == fam and c["target"] == t and c["mod"] == mod)
    reg = {}
    for name, e in ((o[q["first"]], c["claim"]["A"]), (o[1 - q["first"]], c["claim"]["B"])):      # claim A is the group listed at position 'first' of the question
        h = {f: held(f, e) for f in ("H1", "H2")}; reg[name] = dict(H1=list(h["H1"]), H2=list(h["H2"]), pooled=list(S.ivw([h["H1"], h["H2"]])))
    assert all(abs((reg[o[i]]["H1"][0] + reg[o[i]]["H2"][0]) / 2 - q["eff"][i]) < 0.02 for i in (0, 1)), (qid, reg, q["eff"])   # the groups are matched to the options as in the question bank
    # the stored answer holds in both held-out regions: for a named group, the same order of the absolute effects; for 'no clear difference' nothing to check here (the judge's interval rule)
    if q["gold"] != 2:
        g, b = o[q["gold"]], o[1 - q["gold"]]; assert all(abs(reg[g][f][0]) > abs(reg[b][f][0]) for f in ("H1", "H2")), (qid, reg)
    ex = dict(id=qid, use=use, fam=fam, split=q["split"], question=q["question"], options=o, gold=o[q["gold"]], regions=reg,
              open={n: dict(asked=o[R[r]["sub|" + qid][1]], position_free=o[R[r]["sub|" + qid][0]]) for n, r in OPEN.items()},
              frontier={n: dict(asked=o[F["sub|" + qid][(m, 0)]], swapped=o[F["sub|" + qid][(m, 1)]]) for n, m in FRONT.items()},
              frontier_same_in_both_orders=all(F["sub|" + qid][(m, 0)] == F["sub|" + qid][(m, 1)] for m in FRONT.values()),
              trained=[o[R[r]["sub|" + qid][0]] for r in TRAINED])
    a = AOU.get(qid)
    if a and a.get("H1"):
        assert a["groups"] == [c["claim"]["A"]["where"], c["claim"]["B"]["where"]], (qid, a["groups"])      # the export lists the groups as claim A, claim B; its verdict 0 / 1 names them in that order
        ao = [o[q["first"]], o[1 - q["first"]]]
        ex["aou"] = {name: dict(H1=a["H1"][i], H2=a["H2"][i], pooled=list(S.ivw([tuple(a["H1"][i]), tuple(a["H2"][i])]))) for i, name in enumerate(ao)}
        v = a["verdict"]; ex["aou_verdict"] = ao[int(v)] if v in ("0", "1") else "no clear difference" if v == "2" else v; ex["aou_same_answer"] = ex["aou_verdict"] == ex["gold"]
    else: ex["aou"] = None; ex["aou_verdict"] = None; ex["aou_same_answer"] = None
    out["examples"][use] = ex
    print(f"{use} | {qid} | pool {len(pool[use])} | answer: {ex['gold']}\n   UK Biobank pooled:", {k: [round(v, 3) for v in r["pooled"]] for k, r in reg.items()}, "\n   All of Us:", ex["aou_verdict"], ({k: [round(v, 3) for v in r["pooled"]] for k, r in ex["aou"].items()} if ex["aou"] else None),
          "\n   open:", ex["open"], "\n   frontier:", ex["frontier"], "\n   trained:", ex["trained"])
# ---- in general: three-option accuracy of the five models on all 587 questions (open models position-free, frontier models in the asked order), and the best fixed answer
acc = {n: 100 * sum(R[r][x["id"]][0] == x["gold"] for x in SUB) / len(SUB) for n, r in OPEN.items()}      # open models: the position-free answer, as in the paper's tables
for n, m in FRONT.items():
    assert all((m, 0) in F[x["id"]] for x in SUB), n; acc[n] = 100 * sum(F[x["id"]][(m, 0)] == x["gold"] for x in SUB) / len(SUB)
none = [x for x in SUB if x["gold"] == 2]
out["general"] = dict(n=len(SUB), n_none=len(none), acc=acc, fixed_none=100 * len(none) / len(SUB),
                      picks_a_group_on_none={n: 100 * sum(F[x["id"]][(m, 0)] != 2 for x in none) / len(none) for n, m in FRONT.items()},
                      open_picks_a_group_on_none={n: 100 * sum(R[r][x["id"]][0] != 2 for x in none) / len(none) for n, r in OPEN.items()},
                      trained_acc=100 * sum(R[r][x["id"]][0] == x["gold"] for r in TRAINED for x in SUB) / (len(TRAINED) * len(SUB)))
print("pool sizes:", out["pool"], "| accuracy:", {k: round(v, 1) for k, v in acc.items()}, "| always 'no clear difference':", round(out["general"]["fixed_none"], 1), "| a group named on no-difference questions:", {k: round(v, 1) for k, v in out["general"]["picks_a_group_on_none"].items()})
json.dump(out, open(H + "out/context_examples.json", "w"), indent=1); os.chmod(H + "out/context_examples.json", 0o600)
