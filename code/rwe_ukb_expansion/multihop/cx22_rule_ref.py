#!/usr/bin/env python3
"""Context questions: an ENTITY-BLIND reference that does read the group of people.
For every held-out question it answers with the commonest verified answer of the TRAINING questions that share the question's template and group, and never
looks at the start entity. Levels, first one with training questions wins:
   1  same form, family, grouping variable, targets and group   (the template of cx20_score.py, plus the group)
   2  same form, family, grouping variable and group            (answers counted by name; only names offered in this question count)
   3  same form, grouping variable and group
   4  same form and group
   5  the first option
For profile questions (two attributes) two levels come first: -1 the template with the second attribute and its side, 0 the same without the targets.
A model that only learnt 'in this group the answer to this kind of question is usually X' scores what this rule scores. What a model has above it is specific
to the entity. Two variants: 'rule' learns from the context training set of cx40_train.py (suite_cx_train.json, flip pairs only);
'rule2' learns from that set plus the stable training pairs (suite_cx_stable_train.json), so it also knows how often answers do not change.
Output in the format of drugbench/db_eval.py, so cx20_score.py and cx21_summary.py score it beside the models:
   drugbench/out/{cx,cs,px,ps}_rule.json, _rule2.json, and {px,ps}_rule1a.json (learnt from the single-attribute training set only)
Usage: python cx22_rule_ref.py"""
import collections, hashlib, json, os
H = os.path.dirname(os.path.abspath(__file__)) + "/"; B = os.path.dirname(H.rstrip("/")) + "/"
def keys(x):
    m = x["meta"]; f, fam, mod = m["form"], m["fam"], m["mod"]; g = m.get("group", "w")
    tg = "+".join(sorted(n for n in m.get("names", []) if n != "no clear difference")) if f in ("cmp", "pick3") else x["id"].split("|")[-2] if "group" in m else m.get("target", "")
    K = [(1, f, fam, mod, tg, g), (2, f, fam, mod, g), (3, f, mod, g), (4, f, g)]
    if "other" in m: K = [(-1, f, fam, mod, m["other"], m["other_side"], tg, g), (0, f, fam, mod, m["other"], m["other_side"], g)] + K          # profile questions: the second attribute first
    return K
def name(x): return x["meta"].get("gold_name") or x["meta"]["names"][x["gold"]] if "names" in x["meta"] else str(x["gold"])
def learn(files):
    C = collections.defaultdict(collections.Counter)
    for f in files:
        for x in json.load(open(H + f)):
            if x["mode"] != "letter" or x["meta"].get("form") not in ("cmp", "evid", "size", "pick3", "where", "mod"): continue
            for k in keys(x): C[k][name(x)] += 1
    return C
def answer(x, C):
    names = x["meta"].get("names") or [str(i) for i in range(len(x["labels"]))]
    for k in keys(x):
        c = [(n, v) for n, v in C.get(k, {}).items() if n in names]
        if c: return names.index(sorted(c, key=lambda t: (-t[1], t[0]))[0][0]), k[0]
    return 0, 5
FORMS = ("cmp", "evid", "size", "pick3", "where", "mod")
JOBS = [("rule", ["suite_cx_train.json"], [("cx", "suite_cx.json"), ("cs", "suite_cx_stable.json")]),
        ("rule2", ["suite_cx_train.json", "suite_cx_stable_train.json"], [("cx", "suite_cx.json"), ("cs", "suite_cx_stable.json")]),
        # profile bank (cx11_profile_build.py). rule1a: what the single-attribute training set of cx40_train.py can give (the rule ignores the second attribute)
        ("rule1a", ["suite_cx_train.json"], [("px", "suite_px.json"), ("ps", "suite_px_stable.json")]),
        ("rule", ["suite_px_train.json"], [("px", "suite_px.json"), ("ps", "suite_px_stable.json")]),
        ("rule2", ["suite_px_train.json", "suite_px_stable_train.json"], [("px", "suite_px.json"), ("ps", "suite_px_stable.json")])]
for tag, files, targets in JOBS:
    if not all(os.path.exists(H + f) for f in files): continue
    C = learn(files)
    for prefix, suite in targets:
        if not os.path.exists(H + suite): continue
        S = [x for x in json.load(open(H + suite)) if x["mode"] == "letter" and x["meta"].get("form") in FORMS]
        res = {}; lev = collections.Counter(); ok = collections.Counter(); n = collections.Counter()
        for x in S:
            p, l = answer(x, C); res[x["id"]] = dict(pred=p, status="rule level %d" % l); lev[l] += 1; ok[x["meta"]["form"]] += p == x["gold"]; n[x["meta"]["form"]] += 1
        out = B + f"drugbench/out/{prefix}_{tag}.json"
        json.dump(dict(name=f"{prefix}_{tag}", model="entity-blind group rule", adapter=None, suite=suite, sha=hashlib.sha256(open(H + suite, "rb").read()).hexdigest(), system=None, res=res, learnt_from=files, levels=dict(lev)), open(out, "w"))
        print(tag, prefix, "| questions", len(S), "| level used", dict(sorted(lev.items())), "| item accuracy", {f: round(100 * ok[f] / n[f], 1) for f in sorted(n)}, flush=True)
