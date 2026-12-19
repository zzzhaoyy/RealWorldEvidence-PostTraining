#!/usr/bin/env python3
"""A new question design: SINGLE-EFFECT questions (one entity, one target; which way, or how large). The existing UK Biobank families only ask 'which of two is stronger'
(absolute size), so the sign and the size of an effect are never asked. Built from the same effect grid; answers verified in the two held-out regions (H1, H2). No patient data.
  C2B sign   'Is <measurement> higher or lower in adults with a history of <condition>?'                    higher / lower / no clear difference
  B2C sign   'Does a higher baseline <biomarker> go with a higher or a lower rate of new <condition>?'       higher rate / lower rate / no clear difference
  R2B sign   'After the first prescription of <drug class>, does <measurement> rise or fall?'                rises / falls / no clear change
  C2D size   'How does the rate of a NEW diagnosis of <target> compare in adults who already had <condition>?'
             more than twice as high / raised, but less than twice / not clearly raised      (the sign is almost always 'raised', so the size is asked instead)
Genetic families are left out (86-97% of their single effects are 'no clear difference').
Gold (dv_spec.verdict on the single effect, pooled over H1 and H2): a direction needs |d| >= margin (1.2-fold or 0.08 SD), |z| >= 3.5 and the same sign in both regions;
'no clear difference' needs |d| + 1.96 se <= margin; everything else is dropped. C2D size: 'more than twice' needs the pooled estimate AND both regions above log 2 with the
95% interval above log 2; 'less than twice' needs a clear raised effect with the 95% interval below log 2; 'not clearly raised' = the 'no clear difference' verdict.
Splits follow the entities (as in the comparison questions). Evaluation questions never name a training entity as target; training questions never name an evaluation entity.
Outputs: train/E_all.json (training rows), suite_eff.json (validation + test items in the format of suite.json; set names eff_val / eff_test), out/eff_refs.json (references)
Usage: python e10_effect_questions.py"""
import sys, os, json, hashlib, collections, math, random
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; ROOT = "/path/to/workspace/CVD_ModelBased/discovery/"; sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "kgx")
import dv_spec as S, kgenv as K
G = json.load(open(ROOT + "out/rl/grid.json")); T2 = K.T2; train = {p for p in T2 if T2[p]["split"] == "train"}; LOG2 = math.log(2.0)
def held(fold, e):
    f = ROOT + "out/judge/" + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
    if not os.path.exists(f): return None
    x = json.load(open(f))["x"]; return tuple(x) if x else None
def is_eval_entity(t): return any((p + t) in T2 and T2[p + t]["split"] != "train" for p in ("C_", "G_", "R_"))
def is_train_entity(t): return any((p + t) in train for p in ("C_", "G_", "R_"))
TEXT = {"C2B": lambda e, t: (f"Disease profile. Compare adults with a history of condition {e} with adults without it. Is the measurement {t} higher or lower in those with the condition (standardised mean difference of at least 0.08 SD either way)? A name ending in _pslope6 is the yearly trend of that measurement in primary care.", ["higher", "lower", "no clear difference"]),
        "B2C": lambda e, t: (f"Risk factors. Consider new diagnoses of condition {e} after baseline. Does a higher baseline value of the biomarker {t} go with a higher or a lower rate of this diagnosis (hazard ratio per SD, adjusted for age and sex; at least 1.2-fold either way)?", ["higher rate", "lower rate", "no clear difference"]),
        "R2B": lambda e, t: (f"Drug response. Consider first-time starters of the drug class {e}. Relative to matched people who did not start it, does the primary-care measurement {t} rise or fall after the first prescription (by at least 0.08 SD)?", ["rises", "falls", "no clear change"]),
        "C2D": lambda e, t: (f"Disease course. Compare adults who already had condition {e} at baseline with adults who had not. How does the age- and sex-standardised rate of a NEW diagnosis of {t} after baseline compare between the two groups?", ["more than twice as high (rate ratio above 2)", "raised, but less than twice as high (rate ratio between 1.2 and 2)", "not clearly raised (rate ratio below 1.2)"])}
rows = []; drop = collections.Counter()
for pid in sorted(G):
    x = T2[pid]; sp = x["split"]
    for c in G[pid]:
        fam = c["fam"]
        if fam not in TEXT: continue
        if sp != "train" and is_train_entity(c["target"]): drop["eval question names a training entity"] += 1; continue
        if sp == "train" and is_eval_entity(c["target"]): drop["training question names an evaluation entity"] += 1; continue
        h1, h2 = held("H1", c["claim"]["E"]), held("H2", c["claim"]["E"])
        if not (h1 and h2): drop["no held-out estimate"] += 1; continue
        v, d, s = S.verdict(c["claim"], {"H1": [h1], "H2": [h2]})
        if fam == "C2D":
            if v == 2: gold = 2
            elif v == 0 and d - 1.96 * s > LOG2 and h1[0] > LOG2 and h2[0] > LOG2: gold = 0
            elif v == 0 and d + 1.96 * s < LOG2: gold = 1
            else: drop["C2D: size not decided (or lowered)"] += 1; continue
        else:
            if v not in (0, 1, 2): drop[f"{fam}: sign not decided"] += 1; continue
            gold = int(v)
        q, opts = TEXT[fam](x["entity"], c["target"])
        rows.append(dict(qid=f"E|{pid}|{fam}|{c['target']}", pid=pid, kind=x["kind"], cluster=x["cluster"], split=sp, fam=fam, target=c["target"], question=q, options=opts, gold=gold, eff=[round(d, 4), round(s, 4)], d_region=[round(c["d"], 4), round(c["se"], 4)]))
SYS = K.SYS["none"]
def messages(q, order):
    """order: permutation of the first two options (the third stays last)"""
    o = [q["options"][order[0]], q["options"][order[1]], q["options"][2]]
    return [{"role": "system", "content": SYS}, {"role": "user", "content": q["question"] + "\n\nOptions:\n" + "\n".join(f"{'ABC'[i]}. {t}" for i, t in enumerate(o)) + "\n\nAnswer (A, B or C):"}]
def gold_in(q, order): return 2 if q["gold"] == 2 else order.index(q["gold"])
# training rows: the first two options in a random order per question (so that the letter is not tied to 'higher')
rnd = random.Random(20261201); tr = []
for q in rows:
    if q["split"] != "train": continue
    order = [0, 1] if rnd.random() < 0.5 else [1, 0]; g = gold_in(q, order)
    tr.append(dict(id="ukb|eff|" + q["qid"], cohort="ukb", qid=q["qid"], family=q["fam"], form="eff", gold=g, source_split="train", pid=q["pid"], messages=messages(q, order) + [{"role": "assistant", "content": "ABC"[g]}]))
os.makedirs(HERE + "train", exist_ok=True); json.dump(tr, open(HERE + "train/E_all.json", "w"))
# evaluation items (suite format; d10_eval scores both orders of the first two options when swap is true)
suite = [dict(id=f"ukb|{q['split']}|eff|{q['qid']}", set="eff_" + q["split"], messages=messages(q, [0, 1]), n_opt=3, gold=q["gold"], swap=True, core=True, meta=dict(family=q["fam"], pid=q["pid"], target=q["target"], cluster=q["cluster"], eff=q["eff"])) for q in rows if q["split"] != "train"]
json.dump(suite, open(HERE + "suite_eff.json", "w"))
# references that know nothing about the entity: commonest answer of the family among the training questions; the commonest answer for the same TARGET among the training entities (family commonest if the target is new)
famc = collections.defaultdict(collections.Counter); tgt = collections.defaultdict(collections.Counter)
for q in rows:
    if q["split"] == "train": famc[q["fam"]][q["gold"]] += 1; tgt[(q["fam"], q["target"])][q["gold"]] += 1
refs = {f"ukb|{q['split']}|eff|{q['qid']}": dict(family=famc[q["fam"]].most_common(1)[0][0], target=(tgt[(q["fam"], q["target"])].most_common(1)[0][0] if tgt[(q["fam"], q["target"])] else famc[q["fam"]].most_common(1)[0][0]), target_seen=bool(tgt[(q["fam"], q["target"])])) for q in rows if q["split"] != "train"}
json.dump(refs, open(HERE + "out/eff_refs.json", "w"))
print("dropped:", dict(drop))
for sp in ("train", "val", "test"):
    qs = [q for q in rows if q["split"] == sp]; print(f"{sp}: {len(qs)} questions, {len({q['pid'] for q in qs})} entities")
    for fam in TEXT:
        f = [q for q in qs if q["fam"] == fam]; c = collections.Counter(q["gold"] for q in f); ids = [f"ukb|{q['split']}|eff|{q['qid']}" for q in f]
        ref = "" if sp == "train" else f" | commonest of the family {100 * np.mean([refs[i]['family'] == q['gold'] for i, q in zip(ids, f)]):.1f} | commonest for the target {100 * np.mean([refs[i]['target'] == q['gold'] for i, q in zip(ids, f)]):.1f} (target seen in training {100 * np.mean([refs[i]['target_seen'] for i in ids]):.0f}%)"
        print(f"   {fam}: {len(f):5d} | options {TEXT[fam]('x', 'y')[1]} -> {c[0]} / {c[1]} / {c[2]}{ref}")
ex = [q for q in rows if q["split"] == "test"]; random.Random(1).shuffle(ex)
for fam in TEXT:
    q = next(q for q in ex if q["fam"] == fam); print(f"\n[{fam}] {q['question']}\n   options {q['options']} | verified answer: {q['options'][q['gold']]} | pooled held-out estimate {q['eff'][0]:+.3f} (se {q['eff'][1]:.3f})")
