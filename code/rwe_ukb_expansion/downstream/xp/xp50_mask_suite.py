#!/usr/bin/env python3
"""xp50 (2026-12-17): the same validation-entity questions with the NAME OF THE UNSEEN ENTITY REMOVED. Splits a trained model's answer into what it takes over from
the training entities (still available without the name) and what it knows about the entity itself (gone without the name).
Every directional question of suite_gconf.json; the asked entity's name is replaced by 'unnamed_condition_1' (drug class: 'unnamed_drug_1', variant: 'unnamed_variant_1'),
the second entity of a two-entity question by '..._2'. Targets and everything else stay. Usage: python xp/xp50_mask_suite.py -> xp/suite_mask.json"""
import json, os, re, sys, collections
HX = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, HX); import xp_common as X
T2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json")); WORD = dict(cond="condition", drug="drug", gene="variant"); OUT = HX + "suite_mask.json"; S = []; miss = collections.Counter()
for x in X.load_suite("suite_gconf.json"):
    if x["gold"] == 2: continue
    y = json.loads(json.dumps(x)); t = y["messages"][1]["content"]; ok = True
    for j, p in enumerate(X.ents(x), 1):
        nm = T2[p]["entity"]; pat = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(nm) + r"(?![A-Za-z0-9_])"); t, n = pat.subn(f"unnamed_{WORD[T2[p]['kind']]}_{j}", t); ok &= n >= 1
    if not ok: miss[x["meta"]["type"]] += 1; continue
    y["messages"][1]["content"] = t; y["id"] = "mask|" + x["id"]; y["set"] = "mask"; S.append(y)
print(len(S), "masked questions;", "name not found in", dict(miss)); print(collections.Counter(x["meta"]["type"].split("|")[0] for x in S))
for o in ("row", "col", "sgn", "con"): print("\n", [x for x in S if x["meta"]["type"].startswith(o)][0]["messages"][1]["content"][:420].replace("\n", " / "))
if not os.path.exists(OUT): json.dump(S, open(OUT, "w"))
