#!/usr/bin/env python3
"""Exposure experiment (2026-12-08, review memo 2.4 'prior-conflict' / 2.5 'population-specific'): can cohort evidence ABOUT an entity move the model against its prior?

Setting. Every UK Biobank effect exists in three disjoint groups of people: the discovery region D and the held-out regions H1 + H2. Test gold = H1 + H2 only.
The main model never sees a test entity, so on a test entity it can only read out its prior (INV run, d31); that is why 'true = permuted' on prior-wrong questions.
Here the region-D evidence of HALF of the test entities is put into training as questions with answers (the split IN / OUT of c10_build_inject.py: 13 / 13 test
clusters, seed 0, fixed on 2026-12-03 before any result of this experiment). Gold stays H1 + H2, other people. One run then compares IN with OUT questions.

Two kinds of evidence, each with a control that keeps the questions and moves the evidence to the wrong entity:
  XV  verdicts  the UK Biobank test comparisons whose entities are all IN (one entity / two targets; two IN entities / one target), answered by region D alone
                with the analyst's rule dv_spec.oracle_D uses (a direction needs |z| >= 1.96 and a difference of at least the margin, otherwise 'no clear difference').
                Option order of the first two options is redrawn (seed), so the letter is not copied from the test item.
  XF  facts     single-effect questions (e10 wording: which way / how large) about IN entities, answered by region D alone. A comparison then needs two such facts.
                Added on top of sft_plusE (single-effect questions of the training entities), so the form itself is not new.
  *_perm        entity-permuted evidence: the IN clusters are rotated by one position in a seeded random order and every entity takes the region-D answer of the
                same question about its image entity (same family, same targets). Rows without an image question are dropped from BOTH arms (matched sets).
                This carries real cohort evidence about another entity, but the mapping is not necessarily bijective and the matched-row filter does not preserve
                answer counts, globally or within question types. This is an evidence-reassignment control, not a label-count-matched permutation.
                t51_build_exposure_matched.py adds a separate count-matched XV control without changing these original files.
Outputs: train/X_V_true.json, X_V_perm.json (sft_joint + rows), train/X_F_true.json, X_F_perm.json (sft_plusE + rows), out/exposure_build.json (counts only).
The exposure rows carry source_split 'train' because train_any.py requires it; their real origin is in the fields exposure / label_source.
Aggregates of region D only (grid.json); no participant data. Usage: python t50_build_exposure.py"""
import json, math, os, random, collections, hashlib, re
H = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; B = "/path/to/workspace/rwe_ukb_expansion_20261130/"
G = json.load(open(D + "out/rl/grid.json")); T2 = json.load(open(D + "out/rl/table2.json")); S = json.load(open(H + "suite.json"))
SPL = json.load(open(B + "cpt_focus_v1/why_cpt/data/inject_split.json")); IN = set(SPL["in_entities"]); OUT = set(SPL["out_entities"]); INCL = list(SPL["in_clusters"])
assert all(T2[p]["split"] == "test" for p in IN | OUT) and not IN & OUT
MARGIN = {"logratio": math.log(1.2), "sd": 0.08}; SCALE = {"C2D": "logratio", "B2C": "logratio", "G2D": "logratio", "G2C": "logratio", "C2B": "sd", "R2B": "sd", "G2B": "sd"}
CELL = {(p, c["fam"], c["target"]): c for p, cs in G.items() for c in cs if c.get("d") is not None and c.get("se") and math.isfinite(c["d"])}
def cmp_verdict(ca, cb, fam):
    """which of two region-D effects is further from no effect; 0 first, 1 second, 2 no clear difference (95% rule + margin)"""
    d = abs(ca["d"]) - abs(cb["d"]); s = math.hypot(ca["se"], cb["se"])
    return 2 if abs(d) / s < 1.96 or abs(d) < MARGIN[SCALE[fam]] else (0 if d > 0 else 1)
# ---- the entity permutation: rotate the IN clusters (seeded order), entity j of a cluster -> entity j (mod size) of the next cluster of the same kind
rng = random.Random(20261208); order = sorted(INCL); rng.shuffle(order)
byc = collections.defaultdict(list)
for p in sorted(IN): byc[(T2[p]["kind"], T2[p]["cluster"])].append(p)
PI = {}
for kind in sorted({k for k, _ in byc}):
    cl = [c for c in order if (kind, c) in byc]
    assert len(cl) >= 2, kind
    for i, c in enumerate(cl):
        nxt = byc[(kind, cl[(i + 1) % len(cl)])]
        for j, p in enumerate(byc[(kind, c)]): PI[p] = nxt[j % len(nxt)]
assert all(PI[p] != p and T2[PI[p]]["cluster"] != T2[p]["cluster"] for p in PI)
# ---- XV: verdict rows from the suite's UK Biobank test comparisons
def swap_user(u):
    head, rest = u.split("\n\nOptions:\n", 1); opts, tail = rest.split("\n\n", 1); L = opts.split("\n")
    assert len(L) == 3 and L[0].startswith("A. ") and L[1].startswith("B. ") and L[2].startswith("C. "), L
    return head + "\n\nOptions:\nA. " + L[1][3:] + "\nB. " + L[0][3:] + "\n" + L[2] + "\n\n" + tail
def cells_of(m):
    f = m["family"]
    return ((m["pid"], f, m["target"]), (m["pid_b"], f, m["target"])) if "pid_b" in m else ((m["pid"], f, m["a"]), (m["pid"], f, m["b"]))
def image(m):
    """the same question about the image entities"""
    f = m["family"]
    return ((PI[m["pid"]], f, m["target"]), (PI[m["pid_b"]], f, m["target"])) if "pid_b" in m else ((PI[m["pid"]], f, m["a"]), (PI[m["pid"]], f, m["b"]))
XV = {"true": [], "perm": []}; cnt = collections.Counter(); agree = collections.Counter(); same = 0
rs = random.Random(20261209)
for x in S:
    if x["set"] not in ("ukb_test_within", "ukb_test_cross") or not x["core"]: continue
    m = x["meta"]; ents = [m["pid"]] + ([m["pid_b"]] if "pid_b" in m else [])
    form = "cross" if "pid_b" in m else "within"
    if not all(e in IN for e in ents): cnt[f"{form}: not all IN"] += 1; continue
    ca, cb = cells_of(m); ia, ib = image(m)
    if ca not in CELL or cb not in CELL: cnt[f"{form}: no region-D cell"] += 1; continue
    if ia not in CELL or ib not in CELL: cnt[f"{form}: no image question"] += 1; continue
    vt = cmp_verdict(CELL[ca], CELL[cb], m["family"]); vp = cmp_verdict(CELL[ia], CELL[ib], m["family"])
    agree[(int(x["gold"]), vt)] += 1; same += vt == vp; cnt[f"{form}: kept"] += 1
    sw = rs.random() < 0.5; msgs = [x["messages"][0], {"role": "user", "content": swap_user(x["messages"][1]["content"]) if sw else x["messages"][1]["content"]}]
    for arm, v in (("true", vt), ("perm", vp)):
        g = v if v == 2 or not sw else 1 - v
        XV[arm].append(dict(id="ukb|xv|" + x["id"], cohort="ukb", qid=x["id"], family=m["family"], form=form, gold=g, source_split="train", exposure="region D verdict, test entity (IN)",
                            label_source="region D only (analyst's 95% rule); " + ("own entity" if arm == "true" else "image entity of the cluster rotation"),
                            messages=msgs + [{"role": "assistant", "content": "ABC"[g]}]))
# ---- XF: single-effect rows (e10 wording), region D only
TEXT = {"C2B": lambda e, t: (f"Disease profile. Compare adults with a history of condition {e} with adults without it. Is the measurement {t} higher or lower in those with the condition (standardised mean difference of at least 0.08 SD either way)? A name ending in _pslope6 is the yearly trend of that measurement in primary care.", ["higher", "lower", "no clear difference"]),
        "B2C": lambda e, t: (f"Risk factors. Consider new diagnoses of condition {e} after baseline. Does a higher baseline value of the biomarker {t} go with a higher or a lower rate of this diagnosis (hazard ratio per SD, adjusted for age and sex; at least 1.2-fold either way)?", ["higher rate", "lower rate", "no clear difference"]),
        "R2B": lambda e, t: (f"Drug response. Consider first-time starters of the drug class {e}. Relative to matched people who did not start it, does the primary-care measurement {t} rise or fall after the first prescription (by at least 0.08 SD)?", ["rises", "falls", "no clear change"]),
        "C2D": lambda e, t: (f"Disease course. Compare adults who already had condition {e} at baseline with adults who had not. How does the age- and sex-standardised rate of a NEW diagnosis of {t} after baseline compare between the two groups?", ["more than twice as high (rate ratio above 2)", "raised, but less than twice as high (rate ratio between 1.2 and 2)", "not clearly raised (rate ratio below 1.2)"])}
E_SRC = open(H + "e10_effect_questions.py").read()
assert all(TEXT[f]("EE", "TT")[0].split("EE")[0] in E_SRC for f in TEXT), "wording drifted from e10_effect_questions.py"
def eff_verdict(c, fam):
    d, s = c["d"], c["se"]; clear = abs(d) / s >= 1.96 and abs(d) >= MARGIN[SCALE[fam]]
    if fam == "C2D":
        if not clear: return 2
        if d < 0: return None                      # a clearly lowered rate has no option in this design (e10 drops it too)
        return 0 if d > math.log(2.0) else 1
    return 2 if not clear else (0 if d > 0 else 1)
def is_train_entity(t): return any((p + t) in T2 and T2[p + t]["split"] == "train" for p in ("C_", "G_", "R_"))
SYS = S[0]["messages"][0]["content"]; XF = {"true": [], "perm": []}; sameF = 0; rf = random.Random(20261210)
for (p, fam, t), c in sorted(CELL.items()):
    if p not in IN or fam not in TEXT: continue
    if is_train_entity(t): cnt["fact: names a training entity"] += 1; continue      # as in e10: evaluation-entity questions never name a training entity
    ci = CELL.get((PI[p], fam, t))
    if ci is None: cnt["fact: no image fact"] += 1; continue
    vt, vp = eff_verdict(c, fam), eff_verdict(ci, fam)
    if vt is None or vp is None: cnt["fact: lowered C2D rate"] += 1; continue
    q, opts = TEXT[fam](T2[p]["entity"], t); order = [0, 1] if rf.random() < 0.5 else [1, 0]; o = [opts[order[0]], opts[order[1]], opts[2]]
    user = q + "\n\nOptions:\n" + "\n".join(f"{'ABC'[i]}. {w}" for i, w in enumerate(o)) + "\n\nAnswer (A, B or C):"
    cnt["fact: kept"] += 1; sameF += vt == vp
    for arm, v in (("true", vt), ("perm", vp)):
        g = 2 if v == 2 else order.index(v)
        XF[arm].append(dict(id=f"ukb|xf|{p}|{fam}|{t}", cohort="ukb", qid=f"XF|{p}|{fam}|{t}", family=fam, form="eff", gold=g, source_split="train", pid=p, exposure="region D fact, test entity (IN)",
                            label_source="region D only (95% rule); " + ("own entity" if arm == "true" else "image entity of the cluster rotation"),
                            messages=[{"role": "system", "content": SYS}, {"role": "user", "content": user}, {"role": "assistant", "content": "ABC"[g]}]))
# ---- training files
J = json.load(open(B + "data/sft_joint.json")); PE = json.load(open(H + "train/sft_plusE.json"))
def save(name, base, rows):
    out = base + rows; assert len({r["id"] for r in out}) == len(out); random.Random(0).shuffle(out)
    json.dump(out, open(H + f"train/{name}.json", "w")); os.chmod(H + f"train/{name}.json", 0o600); return len(out)
N = {f"X_V_{a}": save(f"X_V_{a}", J, XV[a]) for a in XV}; N.update({f"X_F_{a}": save(f"X_F_{a}", PE, XF[a]) for a in XF})
info = dict(in_entities=len(IN), out_entities=len(OUT), permutation={p: PI[p] for p in sorted(PI)}, counts=dict(cnt), rows=dict(XV=len(XV["true"]), XF=len(XF["true"])), files=N,
            xv_by_form=dict(collections.Counter(r["form"] for r in XV["true"])), xv_by_family=dict(collections.Counter(r["family"] for r in XV["true"])), xf_by_family=dict(collections.Counter(r["family"] for r in XF["true"])),
            xv_gold_vs_D={f"{g}->{v}": n for (g, v), n in sorted(agree.items())}, xv_D_equals_gold=round(100 * sum(n for (g, v), n in agree.items() if g == v) / max(1, sum(agree.values())), 1),
            xv_perm_same_as_true=round(100 * same / max(1, len(XV["true"])), 1), xf_perm_same_as_true=round(100 * sameF / max(1, len(XF["true"])), 1))
json.dump(info, open(H + "out/exposure_build.json", "w"), indent=1)
print(json.dumps({k: v for k, v in info.items() if k != "permutation"}, indent=1))
