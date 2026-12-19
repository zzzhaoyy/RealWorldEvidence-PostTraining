#!/usr/bin/env python3
"""Deficit-guided evidence acquisition: the CONFIRMATORY test (audit R06 / N1, 2026-12-12).
The typed test of g10_build.py (suite_gtest.json, TEST entities) was looked at while the acquisition arms were being designed (per-type results of rounds 1-2
led to the two-level arms DEFU / BALU / HBOS). It is therefore the DEVELOPMENT set of this experiment and supports no confirmatory claim.
This script builds the confirmatory test from the VALIDATION entities of the registry (36 entities in 26 clusters), which no acquisition run has trained on or
been evaluated on, and which never enter the pool (training entities only):
  row / col   kgenv validation comparisons, each asked for the stronger AND for the weaker effect (as the development test does)
  con         effect-modification questions of validation entities (subenv)
  sgn         single-effect questions of validation entities (suite_eff.json, set eff_val)
Types: the 27 types frozen in out/g_types.json (the list is not changed here). A type is SCORED on the confirmatory test when it has at least 25 questions with
a directional answer there (the threshold of the development rule; it depends on verified answers only, never on a model output).
Outputs: suite_gconf.json (set 'gconf'), out/g_conf_types.json. Question text and verified answers only. Usage: python g11_build_confirm.py"""
import json, os, sys, hashlib, collections
H = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"
sys.path.insert(0, D + "kgx"); sys.path.insert(0, D + "subgroup"); import kgenv as K, subenv as SUB
src = open(H + "s10_build_weaker.py").read(); ns = {}; exec(src[src.index("RULES = ["):src.index("S = json.load")], ns); RULES = ns["RULES"]
TYPES = json.load(open(H + "out/g_types.json"))["types"]; MIN_DIR = 25
def weaker(msgs, gold):
    u = msgs[1]["content"]; stem, rest = u.split("\n\nOptions:", 1); hits = [i for i, (o, n) in enumerate(RULES) if o in stem]
    assert len(hits) == 1, (len(hits), stem[:200]); o, n = RULES[hits[0]]
    return [msgs[0], {"role": "user", "content": stem.replace(o, n) + "\n\nOptions:" + rest}], (gold if gold == 2 else 1 - gold)
def item(id_, typ, msgs, gold, meta):
    cs = [str(meta.get("cluster") or meta["pid"])] + ([str(meta.get("cluster_b") or meta["pid_b"])] if meta.get("pid_b") else [])
    return dict(id=id_, set="gconf", messages=msgs[:2], n_opt=3, gold=int(gold), swap=True, core=True, meta=dict(meta, type=typ, clusters=list(dict.fromkeys(cs))))
CONF = []
for form, op in (("within", "row"), ("cross", "col")):
    for q in K.questions(form, "val"):
        m = dict(family=q["fam"], pid=q["pid"], cluster=q["cluster"], src=f"ukb|val|{form}|{q['qid']}")
        if form == "cross": m.update(pid_b=q["pid_b"], cluster_b=q["cluster_b"])
        msgs = K.prompt(q, "none"); CONF.append(item(f"gc|{op}|str|{q['qid']}", f"{op}|str|{q['fam']}", msgs, q["gold"], m))
        mw, gw = weaker(msgs, q["gold"]); CONF.append(item(f"gc|{op}|wk|{q['qid']}", f"{op}|wk|{q['fam']}", mw, gw, m))
for q in SUB.questions("val"):
    CONF.append(item(f"gc|con|{q['qid']}", f"con|-|{q['fam']}", SUB.prompt(q), q["gold"], dict(family=q["fam"], pid=q["pid"], cluster=q["cluster"], mod=q["mod"], src=f"ukb|val|sub|{q['qid']}")))
T2 = K.T2
for x in json.load(open(H + "suite_eff.json")):
    if x["set"] == "eff_val": CONF.append(item("gc|sgn|" + x["id"], f"sgn|-|{x['meta']['family']}", x["messages"], x["gold"], dict(family=x["meta"]["family"], pid=x["meta"]["pid"], cluster=T2[x["meta"]["pid"]]["cluster"], src=x["id"])))
CONF = [x for x in CONF if x["meta"]["type"] in TYPES]; assert len({x["id"] for x in CONF}) == len(CONF)
# every entity of the confirmatory test is a validation entity; none is in the pool or in the development test
ents = {p for x in CONF for p in (x["meta"]["pid"], x["meta"].get("pid_b")) if p}; assert all(T2[p]["split"] == "val" for p in ents), sorted(p for p in ents if T2[p]["split"] != "val")[:5]
pool_p = {x["meta"]["pid"] for x in json.load(open(H + "suite_gpool.json"))}; dev_p = {p for x in json.load(open(H + "suite_gtest.json")) for p in (x["meta"].get("pid"), x["meta"].get("pid_b")) if p}
assert not ents & pool_p and not ents & dev_p
n = collections.Counter(x["meta"]["type"] for x in CONF); nd = collections.Counter(x["meta"]["type"] for x in CONF if x["gold"] != 2); scored = [t for t in TYPES if nd[t] >= MIN_DIR]
json.dump(CONF, open(H + "suite_gconf.json", "w"))
info = dict(rule=dict(types="frozen list of out/g_types.json", min_directional=MIN_DIR), types=TYPES, scored_types=scored, not_scored={t: nd[t] for t in TYPES if t not in scored}, n={t: n[t] for t in TYPES}, directional={t: nd[t] for t in TYPES},
            n_questions=len(CONF), entities=len(ents), clusters=len({c for x in CONF for c in x["meta"]["clusters"]}), sha256=hashlib.sha256(open(H + "suite_gconf.json", "rb").read()).hexdigest())
json.dump(info, open(H + "out/g_conf_types.json", "w"), indent=1)
print(f"confirmatory questions {len(CONF)} | entities {len(ents)} | clusters {info['clusters']} | scored types {len(scored)} of {len(TYPES)} | not scored {info['not_scored']}")
