#!/usr/bin/env python3
"""Graded-reward question forms (for the RL experiments in which the reward has degrees, not right / wrong). Built from the same effect grid as every other UK Biobank
question; all gold values are the estimates pooled over the two held-out regions (H1, H2). No patient data.
  NUM   one entity, one target: 'what is the rate ratio / standardised difference / hazard ratio per SD / change?'   answer = one number
        families C2D (rate ratio), C2B (difference in SD), B2C (hazard ratio per SD), R2B (change in SD). Only cells whose pooled estimate is precise are kept
        (standard error <= 0.10 on the log scale, <= 0.03 SD on the SD scale), so that the gold number means something.
  LIST  one entity, ten candidate targets: 'which THREE have the largest effect?'   answer = three letters
        families C2D and C2B (entities with at least 12 precise cells). The gold is not a single list: any answer is scored by the summed true absolute effect of the three
        chosen targets divided by that of the best three (so near-ties cost little).
Splits follow the entities (train / val / test); evaluation questions never name a training entity as target and training questions never name an evaluation entity.
The training questions of each form are split at random into an SFT half and an RL half (the RL half is also what the supervised control continues on).
Outputs (graded/): cells.json (all usable cells with gold), num_{sft,rl,val,test}.json, list_{sft,rl,val,test}.json, typical.json (entity-blind reference: the median gold of the
same target over the TRAINING entities), stats printed.  Usage: python g10_build.py"""
import sys, os, json, hashlib, collections, math, random
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; ROOT = "/path/to/workspace/CVD_ModelBased/discovery/"; sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "kgx")
import dv_spec as S, kgenv as K
G = json.load(open(ROOT + "out/rl/grid.json")); T2 = K.T2; train = {p for p in T2 if T2[p]["split"] == "train"}
def held(fold, e):
    f = ROOT + "out/judge/" + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
    if not os.path.exists(f): return None
    x = json.load(open(f))["x"]; return tuple(x) if x else None
def is_eval_entity(t): return any((p + t) in T2 and T2[p + t]["split"] != "train" for p in ("C_", "G_", "R_"))
def is_train_entity(t): return any((p + t) in train for p in ("C_", "G_", "R_"))
SCALE = {"C2D": "ratio", "B2C": "ratio", "C2B": "sd", "R2B": "sd"}; SEMAX = {"ratio": 0.10, "sd": 0.03}
SYS = "You are an expert in epidemiology, clinical pharmacology and human genetics. Answer from your own knowledge about what large population cohorts show; no data are available. Reply with ONLY what is asked for, nothing else."
NUMQ = {"C2D": lambda e, t: f"Disease course. Compare adults who already had condition {e} at baseline with adults who had not. What is the age- and sex-standardised rate ratio for a NEW diagnosis of {t} after baseline?\n\nAnswer with one number (for example 1.4):",
        "B2C": lambda e, t: f"Risk factors. Consider new diagnoses of condition {e} after baseline. What is the hazard ratio per 1 SD higher baseline value of the biomarker {t} (adjusted for age and sex)?\n\nAnswer with one number (for example 1.15):",
        "C2B": lambda e, t: f"Disease profile. Compare adults with a history of condition {e} with adults without it. What is the standardised mean difference in the measurement {t} (in SD units; positive = higher in those with the condition)? A name ending in _pslope6 is the yearly trend of that measurement in primary care.\n\nAnswer with one signed number (for example -0.15):",
        "R2B": lambda e, t: f"Drug response. Consider first-time starters of the drug class {e}. Relative to matched people who did not start it, by how much does the primary-care measurement {t} change after the first prescription (in SD units; positive = it rises)?\n\nAnswer with one signed number (for example -0.15):"}
def fmt_gold(fam, d): return f"{math.exp(d):.2f}" if SCALE[fam] == "ratio" else f"{d:+.2f}"
cells = []; drop = collections.Counter()
for pid in sorted(G):
    x = T2[pid]; sp = x["split"]
    for c in G[pid]:
        fam = c["fam"]
        if fam not in SCALE: continue
        if sp != "train" and is_train_entity(c["target"]): drop["eval cell names a training entity"] += 1; continue
        if sp == "train" and is_eval_entity(c["target"]): drop["training cell names an evaluation entity"] += 1; continue
        h1, h2 = held("H1", c["claim"]["E"]), held("H2", c["claim"]["E"])
        if not (h1 and h2): drop["no held-out estimate"] += 1; continue
        d, s = S.ivw([h1, h2])
        if not (math.isfinite(d) and s <= SEMAX[SCALE[fam]]): drop[f"{fam}: imprecise"] += 1; continue
        cells.append(dict(cid=f"{pid}|{fam}|{c['target']}", pid=pid, entity=x["entity"], kind=x["kind"], cluster=x["cluster"], split=sp, fam=fam, target=c["target"], d=round(d, 4), se=round(s, 4)))
json.dump(cells, open(HERE + "cells.json", "w")); print("usable cells", len(cells), "| dropped", dict(drop))
typ = collections.defaultdict(list)
for c in cells:
    if c["split"] == "train": typ[(c["fam"], c["target"])].append(c["d"])
fam_med = {f: float(np.median([c["d"] for c in cells if c["split"] == "train" and c["fam"] == f])) for f in SCALE}
TYP = {f"{f}|{t}": float(np.median(v)) for (f, t), v in typ.items()}; json.dump(dict(target=TYP, family=fam_med), open(HERE + "typical.json", "w"))
def typical(c): return TYP.get(f"{c['fam']}|{c['target']}", fam_med[c["fam"]])
# ---------- NUM
def num_row(c): return dict(id="num|" + c["cid"], form="num", fam=c["fam"], pid=c["pid"], cluster=c["cluster"], target=c["target"], split=c["split"], scale=SCALE[c["fam"]], gold=c["d"], typical=typical(c), source_split=c["split"],
                            messages=[{"role": "system", "content": SYS}, {"role": "user", "content": NUMQ[c["fam"]](c["entity"], c["target"])}, {"role": "assistant", "content": fmt_gold(c["fam"], c["d"])}])
num = [num_row(c) for c in cells]
# ---------- LIST
LISTQ = {"C2D": lambda e: f"Disease course. Compare adults who already had condition {e} at baseline with adults who had not. For which THREE of the new diagnoses below is the age- and sex-standardised rate ratio after baseline furthest from 1?",
         "C2B": lambda e: f"Disease profile. Compare adults with a history of condition {e} with adults without it. Which THREE of the measurements below differ most between the two groups (standardised mean difference, in absolute size)? A name ending in _pslope6 is the yearly trend of that measurement in primary care."}
by = collections.defaultdict(list)
for c in cells:
    if c["fam"] in LISTQ: by[(c["pid"], c["fam"])].append(c)
LET = "ABCDEFGHIJ"; lst = []
for (pid, fam), cs in sorted(by.items()):
    if len(cs) < 12: continue
    sp = cs[0]["split"]; rnd = random.Random(f"list|{pid}|{fam}"); n = 40 if sp == "train" else 12; seen = set()
    for k in range(n):
        cand = rnd.sample(cs, 10); key = tuple(sorted(c["target"] for c in cand))
        if key in seen: continue
        seen.add(key); gain = [abs(c["d"]) for c in cand]; best = sorted(range(10), key=lambda i: -gain[i])[:3]; tg = sorted(range(10), key=lambda i: -abs(typical(cand[i])))[:3]
        if sum(gain[i] for i in best) <= 0: continue
        u = LISTQ[fam](cs[0]["entity"]) + "\n\nOptions:\n" + "\n".join(f"{LET[i]}. {c['target']}" for i, c in enumerate(cand)) + "\n\nAnswer with three letters separated by commas (for example B, E, H):"
        lst.append(dict(id=f"list|{pid}|{fam}|{k}", form="list", fam=fam, pid=pid, cluster=cs[0]["cluster"], split=sp, gains=[round(v, 4) for v in gain], best=best, typical_pick=tg, source_split=sp,
                        messages=[{"role": "system", "content": SYS}, {"role": "user", "content": u}, {"role": "assistant", "content": ", ".join(LET[i] for i in sorted(best))}]))
def norm_gain(q, pick): return sum(q["gains"][i] for i in pick) / sum(q["gains"][i] for i in q["best"])
for name, rows in (("num", num), ("list", lst)):
    tr = [r for r in rows if r["split"] == "train"]; random.Random(name).shuffle(tr); h = len(tr) // 2
    for part, rr in (("sft", tr[:h]), ("rl", tr[h:]), ("val", [r for r in rows if r["split"] == "val"]), ("test", [r for r in rows if r["split"] == "test"])): json.dump(rr, open(HERE + f"{name}_{part}.json", "w"))
    print(f"\n{name}: train {len(tr)} (SFT half {h}, RL half {len(tr) - h}) | val {sum(r['split'] == 'val' for r in rows)} | test {sum(r['split'] == 'test' for r in rows)} | entities train/val/test {[len({r['pid'] for r in rows if r['split'] == s}) for s in ('train', 'val', 'test')]}")
    print("   by family (train / test):", {f: (sum(r["fam"] == f for r in tr), sum(r["fam"] == f and r["split"] == "test" for r in rows)) for f in sorted({r["fam"] for r in rows})})
te = [r for r in num if r["split"] == "test"]
for f in SCALE:
    q = [r for r in te if r["fam"] == f]
    if q: e = np.array([abs(r["typical"] - r["gold"]) for r in q]); g = np.array([r["gold"] for r in q]); t = np.array([r["typical"] for r in q]); print(f"   NUM test {f}: n {len(q)} | gold median {np.median(g):+.2f} (IQR {np.percentile(g, 25):+.2f} .. {np.percentile(g, 75):+.2f}) | entity-blind 'typical' value: mean abs error {e.mean():.3f}, correlation with gold {np.corrcoef(g, t)[0, 1]:.2f} | always the family median: mean abs error {np.abs(g - fam_med[f]).mean():.3f}")
tl = [r for r in lst if r["split"] == "test"]; rnd = random.Random(0)
if tl: print(f"   LIST test: n {len(tl)} | score of the entity-blind typical pick {100 * np.mean([norm_gain(q, q['typical_pick']) for q in tl]):.1f} | random pick {100 * np.mean([norm_gain(q, rnd.sample(range(10), 3)) for q in tl for _ in range(20)]):.1f} | best possible 100")
print("\nexamples:"); print(num[0]["messages"][1]["content"], "->", num[0]["messages"][2]["content"]); print(lst[0]["messages"][1]["content"], "->", lst[0]["messages"][2]["content"], "| gains", lst[0]["gains"]) if lst else None
