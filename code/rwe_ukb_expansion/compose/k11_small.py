#!/usr/bin/env python3
"""Training material of the MATCH experiment: SMALL questions only (2 or 3 candidates, 1 or 2 findings = at most 6 facts), in the check-then-answer form.
  k_sft.json   training conditions; target = the gold table and answer (the model learns the form on entities whose facts it has been taught)
  k_rl.json    VALIDATION conditions: entities whose facts the model was NOT taught, so its own table is often wrong or contradictory - the situation it meets at test time.
               RL rewards the final answer the model reaches from its own imperfect table; the supervised control gets the gold table of the same questions.
The test set stays untouched: match_test of match_suite.json (test conditions, all sizes up to 6 candidates x 4 findings). No patient data.
Usage: python k11_small.py"""
import json, os, sys, random, collections
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; sys.path.insert(0, HERE)
import k10_build as B, kcommon as KC
def small(sp, per_cell, seed):
    rnd = random.Random(seed); ents = sorted(p for p in B.F[sp] if B.T2[p]["kind"] == "cond"); out = []; seen = set()
    for m, c in ((2, 1), (2, 2), (3, 1), (3, 2)):
        made = tries = 0
        while made < per_cell and tries < per_cell * 300:
            tries += 1; e = rnd.choice(ents); keys = [k for k in B.F[sp][e] if k[0] in B.CL]
            if len(keys) < c: continue
            clues = rnd.sample(keys, c)
            if c == 2 and all(B.F[sp][e][k] == 2 for k in clues): continue
            pool = [d for d in ents if d != e and B.T2[d]["cluster"] != B.T2[e]["cluster"] and all(k in B.F[sp][d] for k in clues) and any(B.F[sp][d][k] != B.F[sp][e][k] for k in clues)]
            if len(pool) < m - 1: continue
            cand = rnd.sample(pool, m - 1) + [e]; rnd.shuffle(cand); key = (tuple(sorted(cand)), tuple(sorted(clues)))
            if key in seen: continue
            seen.add(key); made += 1; gold = cand.index(e)
            u = ("Cohort profile. Exactly one of the conditions below fits ALL of the following findings from a large population cohort (adults who have the condition compared with adults who do not):\n"
                 + "\n".join(f"{i + 1}. {B.CL[k[0]][B.F[sp][e][k]].format(t=k[1])}" for i, k in enumerate(clues)) + "\n\nWhich condition is it?\n\nOptions:\n" + "\n".join(f"{B.LET[i]}. {B.T2[p]['entity']}" for i, p in enumerate(cand))
                 + "\n\nAnswer (" + ", ".join(B.LET[:m - 1]) + " or " + B.LET[m - 1] + "):")
            meta = dict(m=m, c=c, steps=m * c, cand=cand, clues=[[k[0], k[1], B.F[sp][e][k]] for k in clues], truth=[[B.F[sp][p][k] for k in clues] for p in cand], cluster=B.T2[e]["cluster"]); msgs = [{"role": "system", "content": B.SYS}, {"role": "user", "content": u}]
            out.append(dict(id=f"ksmall|{sp}|{m}x{c}|{made}", source_split="train", split=sp, gold=gold, meta=meta, direct=msgs, messages=KC.to_check(msgs) + [{"role": "assistant", "content": KC.gold_text(meta, [B.T2[p]["entity"] for p in cand])}]))
    random.Random(seed).shuffle(out); return out
tr = small("train", 400, 11); va = small("val", 400, 12)
json.dump(tr, open(HERE + "k_sft.json", "w")); json.dump(va, open(HERE + "k_rl.json", "w"))
for nm, r in (("k_sft (training conditions)", tr), ("k_rl (validation conditions)", va)): print(nm, len(r), dict(collections.Counter(f"{x['meta']['m']}x{x['meta']['c']}" for x in r)), "| conditions", len({p for x in r for p in x["meta"]["cand"]}), "| answer position", dict(sorted(collections.Counter(x["gold"] for x in r).items())))
print(tr[0]["messages"][1]["content"][-300:]); print("--->"); print(tr[0]["messages"][2]["content"])
