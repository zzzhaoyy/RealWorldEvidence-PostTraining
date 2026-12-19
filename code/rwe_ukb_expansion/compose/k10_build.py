#!/usr/bin/env python3
"""HARDER, MULTI-FACT questions built from the same verified single-effect facts (e10_effect_questions.py: sign of C2B / B2C effects, size of C2D rate ratios; every fact
verified in the two held-out regions). One question needs several facts to be combined, which no single recalled answer can give.
  MATCH   'One of the m conditions below fits ALL of these c findings. Which one?'   (m = 2, 3, 4, 6 candidates; c = 1, 2, 3, 4 findings)
          The findings are verified facts of the true condition. Every candidate has a verified fact for every finding, and every wrong candidate contradicts at least one
          finding, so the answer is unique and can be derived by checking m x c facts. 'steps' = m x c.
Splits follow the entities: training questions use training conditions only, test questions use test conditions only (unseen in training), and - as for all evaluation
questions - never name a training entity as a target. No patient data.
Outputs (compose/): match_train.json (rows with the list of facts needed, for later training), match_suite.json (validation + test items in the format of suite.json for
d10_eval.py; set names match_val / match_test), facts.json.  Usage: python k10_build.py"""
import json, os, sys, random, collections, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; DS = HERE + "../downstream/"; sys.path.insert(0, "/path/to/workspace/CVD_ModelBased/discovery/kgx"); import kgenv as K
T2 = K.T2; F = collections.defaultdict(dict)                                    # F[split][pid][(fam, target)] = gold
for sp in ("train", "val", "test"): F[sp] = collections.defaultdict(dict)
for r in json.load(open(DS + "train/E_all.json")):
    q = r["qid"].split("|"); g = r["gold"]; a = r["messages"][1]["content"].split("\nA. ")[1].split("\n")[0]         # training rows had the first two options in a random order: recover the canonical gold
    fam = q[2]; first = {"C2B": "higher", "B2C": "higher rate", "R2B": "rises", "C2D": "more than twice as high (rate ratio above 2)"}[fam]
    canon = g if g == 2 or a == first else 1 - g; F["train"][q[1]][(fam, q[3])] = canon
for x in json.load(open(DS + "suite_eff.json")): F[x["set"][4:]][x["meta"]["pid"]][(x["meta"]["family"], x["meta"]["target"])] = x["gold"]
CL = {"C2D": ["the rate of a new diagnosis of {t} is more than twice as high", "the rate of a new diagnosis of {t} is raised, but less than twice as high", "the rate of a new diagnosis of {t} is not clearly raised"],
      "C2B": ["the measurement {t} is higher", "the measurement {t} is lower", "the measurement {t} is not clearly different"],
      "B2C": ["a higher baseline {t} goes with a HIGHER rate of new diagnoses of the condition", "a higher baseline {t} goes with a LOWER rate of new diagnoses of the condition", "baseline {t} makes no clear difference to the rate of new diagnoses of the condition"]}
SYS = K.SYS["none"]; LET = "ABCDEF"
def build(sp, per_cell, seed):
    rnd = random.Random(seed); ents = sorted(p for p in F[sp] if T2[p]["kind"] == "cond"); out = []; seen = set()
    for m, c in itertools.product((2, 3, 4, 6), (1, 2, 3, 4)):
        made = 0; tries = 0
        while made < per_cell and tries < per_cell * 400:
            tries += 1; e = rnd.choice(ents); keys = [k for k in F[sp][e] if k[0] in CL]
            if len(keys) < c: continue
            clues = rnd.sample(keys, c)
            if sum(F[sp][e][k] == 2 for k in clues) > max(0, c - 1) - (c > 2): continue          # at most one 'no clear difference' finding when c <= 2 ... keep most findings informative
            pool = [d for d in ents if d != e and T2[d]["cluster"] != T2[e]["cluster"] and all(k in F[sp][d] for k in clues) and any(F[sp][d][k] != F[sp][e][k] for k in clues)]
            if len(pool) < m - 1: continue
            cand = rnd.sample(pool, m - 1) + [e]; rnd.shuffle(cand); key = (tuple(sorted(cand)), tuple(sorted(clues)))
            if key in seen: continue
            seen.add(key); made += 1; gold = cand.index(e)
            u = ("Cohort profile. Exactly one of the conditions below fits ALL of the following findings from a large population cohort (adults who have the condition compared with adults who do not):\n"
                 + "\n".join(f"{i + 1}. {CL[k[0]][F[sp][e][k]].format(t=k[1])}" for i, k in enumerate(clues)) + "\n\nWhich condition is it?\n\nOptions:\n" + "\n".join(f"{LET[i]}. {T2[p]['entity']}" for i, p in enumerate(cand))
                 + "\n\nAnswer (" + ", ".join(LET[:m - 1]) + " or " + LET[m - 1] + "):")
            out.append(dict(id=f"match|{sp}|{m}x{c}|{made}", set="match_" + sp, messages=[{"role": "system", "content": SYS}, {"role": "user", "content": u}], n_opt=m, gold=gold, swap=False, core=True,
                            meta=dict(m=m, c=c, steps=m * c, cand=cand, clues=[[k[0], k[1], F[sp][e][k]] for k in clues], truth=[[F[sp][p][k] for k in clues] for p in cand], cluster=T2[e]["cluster"], clusters=sorted({T2[p]["cluster"] for p in cand}))))
    return out
tr = build("train", 220, 1); va = build("val", 60, 2); te = build("test", 120, 3)
json.dump(tr, open(HERE + "match_train.json", "w")); json.dump(va + te, open(HERE + "match_suite.json", "w")); json.dump({sp: {p: {f"{k[0]}|{k[1]}": v for k, v in d.items()} for p, d in F[sp].items()} for sp in F}, open(HERE + "facts.json", "w"))
for nm, rows in (("train", tr), ("val", va), ("test", te)):
    c = collections.Counter((r["meta"]["m"], r["meta"]["c"]) for r in rows); print(f"{nm}: {len(rows)} questions, {len({p for r in rows for p in r['meta']['cand']})} conditions | by candidates x findings: " + "  ".join(f"{m}x{k}:{c[(m, k)]}" for m in (2, 3, 4, 6) for k in (1, 2, 3, 4)))
    print("   answer position", dict(sorted(collections.Counter(r["gold"] for r in rows).items())), "| finding families", dict(collections.Counter(k[0] for r in rows for k in r["meta"]["clues"])), "| finding answers", dict(collections.Counter(k[2] for r in rows for k in r["meta"]["clues"])))
ex = [r for r in te if r["meta"]["m"] == 4 and r["meta"]["c"] == 3][0]; print("\n" + ex["messages"][1]["content"], "\n-> ", LET[ex["gold"]], "| truth table (rows = options, columns = findings):", ex["meta"]["truth"])
