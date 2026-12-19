#!/usr/bin/env python3
"""Deficit-guided evidence acquisition, step 1: the typed question pool and the typed test suite (2026-12-12).
Request 2026-12-12: the training method should select the evidence a model is weak on. Design fixed here BEFORE any model is run:

  unit of selection  the rule-defined question TYPE  tau = (operator, polarity, cell)
       operator   read from the question form: 'row' one entity, two targets | 'col' one target, two entities | 'con' the same effect in two groups of people
                  (effect modification) | 'sgn' one effect, its direction or size band
       polarity   read from the wording by the closed rule list of s10_build_weaker.py: 'str' which is stronger | 'wk' which is weaker (row / col only)
       cell       the effect table the question reads (the family key; t40_typing.py maps it to variable kinds and effect measure)
  pool   every question about TRAINING entities that the cohort can answer. Each row / col question is put in ONE polarity (hash of its id), so that one released
         cohort answer is one question. Validation and test entities never enter the pool.
  test   the same types on TEST entities: suite.json (ukb_test_within / cross, sub_test), suite_weaker.json (the same comparisons asked for the weaker effect),
         suite_eff.json (eff_test).
  a type is kept when the pool holds >= 60 questions and the test holds >= 25 questions with a directional answer (rule applied here, printed below).

Outputs: suite_gpool.json (pool; format of suite.json, set 'gpool'), suite_gtest.json (test; set 'gtest'), out/g_types.json (counts). Question text and verified
answers only, no patient data. Usage: python g10_build.py"""
import json, os, sys, hashlib, collections
H = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"
sys.path.insert(0, D + "kgx"); sys.path.insert(0, D + "subgroup"); import kgenv as K, subenv as SUB
src = open(H + "s10_build_weaker.py").read(); ns = {}; exec(src[src.index("RULES = ["):src.index("S = json.load")], ns); RULES = ns["RULES"]
MIN_POOL, MIN_TEST_DIR = 60, 25
def weaker(msgs, gold):
    u = msgs[1]["content"]; stem, rest = u.split("\n\nOptions:", 1); hits = [i for i, (o, n) in enumerate(RULES) if o in stem]
    assert len(hits) == 1, (len(hits), stem[:200]); o, n = RULES[hits[0]]
    return [msgs[0], {"role": "user", "content": stem.replace(o, n) + "\n\nOptions:" + rest}], (gold if gold == 2 else 1 - gold)
def h(s): return int(hashlib.blake2b(s.encode(), digest_size=6).hexdigest(), 16)
def item(id_, typ, msgs, gold, meta): return dict(id=id_, set="gpool", messages=msgs[:2], n_opt=3, gold=gold, swap=True, core=True, meta=dict(meta, type=typ))
POOL = []
for form, op in (("within", "row"), ("cross", "col")):
    for q in K.questions(form, "train"):
        msgs = K.prompt(q, "none"); pol = "wk" if h("pol|" + q["qid"]) % 2 else "str"; gold = q["gold"]
        if pol == "wk": msgs, gold = weaker(msgs, gold)
        POOL.append(item(f"gp|{op}|{pol}|{q['qid']}", f"{op}|{pol}|{q['fam']}", msgs, gold, dict(family=q["fam"], pid=q["pid"], cluster=q["cluster"], src=f"ukb|{form}|{q['qid']}")))
for q in SUB.questions("train"):
    POOL.append(item(f"gp|con|{q['qid']}", f"con|-|{q['fam']}", SUB.prompt(q), q["gold"], dict(family=q["fam"], pid=q["pid"], cluster=q["cluster"], mod=q["mod"], src=f"ukb|sub|{q['qid']}")))
for r in json.load(open(H + "train/E_all.json")):
    POOL.append(item(f"gp|sgn|{r['qid']}", f"sgn|-|{r['family']}", r["messages"], r["gold"], dict(family=r["family"], pid=r["pid"], src=r["id"])))
assert len({x["id"] for x in POOL}) == len(POOL)
# test
S = json.load(open(H + "suite.json")); SW = json.load(open(H + "suite_weaker.json")); SE = json.load(open(H + "suite_eff.json")); TEST = []
def titem(x, typ): return dict(x, set="gtest", core=True, meta=dict(x["meta"], type=typ, src_set=x["set"]))
for x in S:
    if x["set"] == "ukb_test_within": TEST.append(titem(x, f"row|str|{x['meta']['family']}"))
    elif x["set"] == "ukb_test_cross": TEST.append(titem(x, f"col|str|{x['meta']['family']}"))
    elif x["set"] == "sub_test": TEST.append(titem(x, f"con|-|{x['meta']['family']}"))
for x in SW:
    if x["set"] == "ukb_test_within_weak": TEST.append(titem(x, f"row|wk|{x['meta']['family']}"))
    elif x["set"] == "ukb_test_cross_weak": TEST.append(titem(x, f"col|wk|{x['meta']['family']}"))
for x in SE:
    if x["set"] == "eff_test": TEST.append(titem(x, f"sgn|-|{x['meta']['family']}"))
assert len({x["id"] for x in TEST}) == len(TEST)
# no test entity in the pool: the pool is built from the 'train' split only; check the entity ids
pool_pids = {x["meta"]["pid"] for x in POOL}; test_pids = {x["meta"].get("pid") for x in TEST}
assert not (pool_pids & test_pids), sorted(pool_pids & test_pids)[:5]
np_, nt, ntd = collections.Counter(x["meta"]["type"] for x in POOL), collections.Counter(x["meta"]["type"] for x in TEST), collections.Counter(x["meta"]["type"] for x in TEST if x["gold"] != 2)
npd = collections.Counter(x["meta"]["type"] for x in POOL if x["gold"] != 2)
keep = sorted(t for t in np_ if np_[t] >= MIN_POOL and ntd[t] >= MIN_TEST_DIR); drop = sorted(set(np_) | set(nt) - set(keep)) ; drop = [t for t in sorted(set(np_) | set(nt)) if t not in keep]
POOL = [x for x in POOL if x["meta"]["type"] in keep]; TEST = [x for x in TEST if x["meta"]["type"] in keep]
json.dump(POOL, open(H + "suite_gpool.json", "w")); json.dump(TEST, open(H + "suite_gtest.json", "w"))
info = dict(rule=dict(min_pool=MIN_POOL, min_test_directional=MIN_TEST_DIR), types=keep, dropped={t: dict(pool=np_[t], test_dir=ntd[t]) for t in drop},
            pool={t: np_[t] for t in keep}, pool_directional={t: npd[t] for t in keep}, test={t: nt[t] for t in keep}, test_directional={t: ntd[t] for t in keep},
            n_pool=len(POOL), n_test=len(TEST), n_types=len(keep))
json.dump(info, open(H + "out/g_types.json", "w"), indent=1)
print(f"types kept {len(keep)} | pool {len(POOL)} | test {len(TEST)}"); print(f"{'type':16s}{'pool':>7s}{'dir':>7s}{'test':>7s}{'dir':>7s}")
for t in keep: print(f"{t:16s}{np_[t]:7d}{npd[t]:7d}{nt[t]:7d}{ntd[t]:7d}")
print("dropped:", info["dropped"])
