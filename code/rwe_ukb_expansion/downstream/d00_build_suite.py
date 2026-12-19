#!/usr/bin/env python3
"""Downstream suite: one file with every closed-book test set, ordered by distance from the training questions. No patient data (question text and verified answers only).
  L0  mimic_seen_*        training conditions, comparisons never trained on (MIMIC keeps 12% of its training-split questions out of every training set)
  L1  ukb_test_*, mimic_test_*   unseen entities, the trained question forms (within = one entity two targets, cross = one target two entities)
  L2  mimic_rev (and UKB reversal pairs, derived from ukb_test_cross in the report)   unseen entities, entity-specific knowledge
  L3  sub_test            unseen entities AND a question form no standard training set contains (effect modification: in which group of people is an effect stronger)
  L5  v4, v4b, v3         a different task format: RWE-Q science comparisons / multi-hop, entity hidden behind a knowledge description, other wording and templates
  L6  medqa, medmcqa, pubmedqa   general medical question answering (public sets; a check that training does not damage what the model already knew)
Each item: id, set, messages (system + user), n_opt, gold, swap (three options with 'no clear difference' last: scored in both orders of the first two), core, meta.
Usage: python d00_build_suite.py  ->  downstream/suite.json"""
import json, os, sys, ast, re, random, hashlib, collections
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; D = "/path/to/workspace/CVD_ModelBased/"; OUT = B + "downstream/"
sys.path.insert(0, D + "discovery/kgx"); sys.path.insert(0, D + "discovery/subgroup"); import kgenv as K, subenv as SUB
SYS = K.SYS["none"]
SYS2 = "You are an expert in epidemiology, clinical pharmacology and human genetics. Answer from your own knowledge; no data are available. Reply with ONLY the letter of the option you judge most likely."
SYS3 = "You are a medical expert. Reply with ONLY the letter of the correct option."
LET = "ABCDEFGHIJ"
def mc(system, text, options, tail="Answer (one letter):"): return [{"role": "system", "content": system}, {"role": "user", "content": text + "\n\nOptions:\n" + "\n".join(f"{LET[i]}. {o}" for i, o in enumerate(options)) + "\n\n" + tail}]
S = []
def add(i, s, messages, n, gold, swap, meta, core=True): S.append(dict(id=i, set=s, messages=messages, n_opt=n, gold=int(gold), swap=bool(swap), core=bool(core), meta=meta))
# ---------- L0-L2: the frozen evaluation questions
EQ = json.load(open(B + "data/eval_questions.json")); rev_groups = sorted({q["group"] for q in EQ if q["split"] == "rev_test"}, key=lambda g: hashlib.sha256(g.encode()).hexdigest())[:600]; keep_rev = set(rev_groups)
h = lambda s: int(hashlib.sha256(s.encode()).hexdigest(), 16) % 1000
for q in EQ:
    key = (q["cohort"], q["split"], q["form"])
    if key in (("ukb", "test", "within"), ("ukb", "test", "cross")): add(q["id"], f"ukb_test_{q['form']}", q["messages"], 3, q["gold"], True, dict(family=q["family"], **q["metadata"]))
    elif key in (("mimic", "test", "within"), ("mimic", "test", "cross")): add(q["id"], f"mimic_test_{q['form']}", q["messages"], 3, q["gold"], True, dict(family=q["family"], clusters=q["condition_clusters"], **q["metadata"]), core=h(q["id"]) < 220)
    elif key in (("mimic", "seen", "within"), ("mimic", "seen", "cross")): add(q["id"], f"mimic_seen_{q['form']}", q["messages"], 3, q["gold"], True, dict(family=q["family"], clusters=q["condition_clusters"]), core=False)
    elif key == ("mimic", "rev_test", "rev") and q["group"] in keep_rev: add(q["id"], "mimic_rev", q["messages"], 3, q["gold"], True, dict(family=q["family"], group=q["group"], clusters=q["condition_clusters"]), core=False)
# ---------- L3: effect modification, test entities
for q in SUB.questions("test"): add("sub|" + q["qid"], "sub_test", SUB.prompt(q), 3, q["gold"], True, dict(family=q["fam"], pid=q["pid"], cluster=q["cluster"], mod=q["mod"], strong=q["strong"]))
# ---------- L5: RWE-Q banks; is the hidden entity one the model was trained on?
T2 = json.load(open(D + "discovery/out/rl/table2.json")); GENE = json.load(open(D + "discovery/out/rl/gene.json")); split_of = {x["entity"]: x["split"] for x in T2.values()}
GMAP = {"9p21": ["rs1333049"], "ABCG2": ["rs2231142"], "ABO": ["rs505922"], "APOA5": ["rs662799"], "APOE2": ["rs7412"], "APOE4": ["rs429358"], "CETP": ["rs708272"], "CRP": ["rs1205"], "F5": ["rs6025"], "FTO": ["rs9939609"], "GIPR": ["rs1800437"],
        "HMGCR": ["rs12916"], "IL6R": ["rs2228145"], "LDLR": ["rs6511720"], "LPA": ["rs10455872", "rs3798220"], "LPL": ["rs328"], "PCSK9": ["rs11591147"], "PNPLA3": ["rs738409"], "SORT1": ["rs12740374"], "TCF7L2": ["rs7903146"]}
CMAP = {"t2d": "type2_diabetes", "ckd": "chronic_kidney_disease", "htn": "hypertension", "af": "atrial_fibrillation", "mood": "mood_disorders", "t2d_ir_def": "type2_diabetes", "ob_healthy_lean": "obesity", "ob_unhealthy_healthy": "obesity",
        "htn_renal": "hypertension", "ckd_dm": "chronic_kidney_disease", "chd_crp": "ischaemic_heart_disease", "af_obese": "atrial_fibrillation"}
def status(hidden):
    """'train' if any hidden entity is a training entity of the UK Biobank question sets; 'heldout' if all mapped entities are validation / test entities; 'no_entity' otherwise"""
    ents = []
    for t in hidden or []:
        t = str(t).split("->")[0].strip().replace(" ", "_")
        ents += GMAP.get(t, []) + ([CMAP[t]] if t in CMAP else []) + ([t] if t in split_of else [])
    ents = [e for e in ents if e in split_of]
    return ("no_entity", []) if not ents else (("train", ents) if any(split_of[e] == "train" for e in ents) else ("heldout", ents))
def opts(q): o = q["options"]; return ast.literal_eval(o) if isinstance(o, str) else o
for name, f in (("v4", "gq4/gq4_candidates.jsonl"), ("v4b", "gq4b/gq4b_candidates.jsonl")):
    for l in open(D + "toolbox/out/" + f):
        q = json.loads(l); o = opts(q); st, ents = status(q.get("hidden")); swap = len(o) == 3 and o[2] == "no clear difference"
        add(f"{name}|{q['qid']}", name, mc(SYS2, q["question"], o), len(o), o.index(q["gold"]), swap, dict(family=q["family"].split(" ")[0], cat=q["cat"], entity_status=st, entities=ents, covariate=q.get("covariate")))
for l in open(D + "toolbox/out/gq3/gq3_candidates.jsonl"):
    q = json.loads(l)
    if q["kind"] != "label": continue
    o = opts(q); st, ents = status([q.get("tag")] + list(q.get("hidden") or []))
    if len(o) > len(LET) or q["gold"] not in o: continue
    add(f"v3|{q['qid']}", "v3", mc(SYS2, q["question"], o), len(o), o.index(q["gold"]), False, dict(family=q["family"][:2], hops=q["hops"], entity_status=st, entities=ents))
# ---------- L6: public general medical QA
P = OUT + "public/"
for i, q in enumerate(json.load(open(P + "medqa_test.json"))): add(f"medqa|{i}", "medqa", mc(SYS3, q["q"], q["options"]), 4, q["gold"], False, {}, core=False)
for i, q in enumerate(json.load(open(P + "medmcqa_val1500.json"))): add(f"medmcqa|{i}", "medmcqa", mc(SYS3, q["q"], q["options"]), 4, q["gold"], False, dict(subject=q["subject"]), core=False)
pm = json.load(open(P + "pubmedqa_labeled.json")); random.Random(0).shuffle(pm)
for i, q in enumerate(pm[:500]): add(f"pubmedqa|{i}", "pubmedqa", mc(SYS3, "Context: " + q["context"][:6000] + "\n\nQuestion: " + q["q"], q["options"]), 3, q["gold"], False, {}, core=False)
assert len({x["id"] for x in S}) == len(S)
json.dump(S, open(OUT + "suite.json", "w"))
c = collections.Counter(x["set"] for x in S); print("suite", len(S), dict(c)); print("core", sum(x["core"] for x in S), "| forward passes: all", sum(2 if x["swap"] else 1 for x in S), "core", sum((2 if x["swap"] else 1) for x in S if x["core"]))
for s in ("v4", "v4b", "v3"): print(s, "entity status", dict(collections.Counter(x["meta"]["entity_status"] for x in S if x["set"] == s)), "| options", dict(collections.Counter(x["n_opt"] for x in S if x["set"] == s)), "| commonest answer", f"{100 * max(collections.Counter(x['gold'] for x in S if x['set'] == s).values()) / c[s]:.1f}%")
