#!/usr/bin/env python3
"""External cohort, drug endpoints, step 2 (2026-12-17): a PUBLIC drug test. Comparison questions whose exposure is the first registered use of a medication in
FinnGen R10 (e34_finngen_drug_fetch.py; public Risteys aggregate hazard ratios), a population no model was trained on. Anyone can rebuild it from the public API.
Drug endpoints (rule): of the endpoints listed by e34, those whose code starts with RX_, plus those whose long name contains 'medication' or 'insulin treatment'
and is neither composite nor an adverse event (no ' and ', no 'adverse effect'). Display names: the FinnGen long name without register notes (NAME_D).
Later diagnoses: the 185 diagnosis endpoints of the disease bank (ext/finngen_r10/endpoints_selected.tsv) plus the 55 added by the rule of
e34b_finngen_drug_dx_fetch.py (Risteys reports a drug endpoint for about 110 outcomes, only 37 of them among the 185).
Cells: hazard ratio of a later diagnosis after the first registered use (lag 0 = whole follow-up), kept under the rules of e31_finngen_bank.py
(0.02 < HR < 50, CI finite, N >= 50, SE(log HR) <= 0.5). A drug and a diagnosis with HR above 20 in either direction count as NESTED (the diagnosis is the
indication by definition, e.g. statins and hypercholesterolaemia) and never meet in a question. Two drugs with HR above 20 between them are never paired.
Forms (wording and selection as in e31):
  find_within  one medication D, two later diagnoses A, B: for which is the HR further from 1?     (groups for the pair-balanced score: same A, B, D differs)
  find_cross   one later diagnosis Y, two medications D1, D2: for which is the HR further from 1?  (groups: same D1, D2, Y differs)
Only questions with a clear true direction, |z| >= 3 with z = (|log HR_a| - |log HR_b|) / sqrt(se_a^2 + se_b^2). A fixed random set of option pairs (seed 0, first 1,500 non-nested diagnosis pairs
that at least two drugs can both answer) is used for every drug, so that the same pair recurs and mixed groups exist. At most 200 questions per drug (find_within) and 2,500 in all (find_cross), seed 0.
Every question keeps the option 'no clear difference' and is scored in forced choice between the two named options.

EVALUATION FIXED BEFORE ANY MODEL SAW A QUESTION (2026-12-17). Runs: the untrained Qwen2.5-7B and the existing seed set trained on UK Biobank and MIMIC-IV only,
the same runs as the FinnGen disease rows of the paper. Nothing is trained for this test. Primary: pair-balanced forced-choice accuracy on find_within
(d25_within_pair.py, entity-blind semantic rules score 50), trained minus untrained, interval over drug clusters. Secondary: find_cross, plain forced-choice
accuracy on both forms, the same for the 14B models. My expectation, written before the run: a gain on find_within of 5 to 15 points, smaller than on the
disease rows, and a wide interval because there are 13 drug clusters.
Output: suite_find.json (d10_eval.py --suite), ext/finngen_r10_drug/bank_info.json"""
import csv, json, math, os, random, itertools, collections, glob
H = os.path.dirname(os.path.abspath(__file__)) + "/"; E = H + "ext/finngen_r10/"; ED = H + "ext/finngen_r10_drug/"
SEL = dict(l.rstrip("\n").split("\t") for l in open(E + "endpoints_selected.tsv")); SEL.update(dict(l.rstrip("\n").split("\t") for l in open(ED + "dx_added.tsv")))
SEL = {k: v.strip(" ,") for k, v in SEL.items()}; ALLD = dict(l.rstrip("\n").split("\t") for l in open(ED + "drug_endpoints.tsv"))
DRUG = {c: n for c, n in ALLD.items() if c.startswith("RX_") or (("medication" in n.lower() or "insulin treatment" in n.lower()) and " and " not in n and "adverse effect" not in n)}
NAME_D = dict(RX_STATIN="statin medication", RX_ANTIHYP="antihypertensive medication", RX_CODEINE_TRAMADOL="codeine or tramadol", RX_PARACETAMOL_NSAID="paracetamol or NSAID medication",
              RX_N05C="hypnotics and sedatives", RX_CROHN_1STLINE="first-line medication for Crohn's disease", RX_CROHN_2NDLINE="second-line medication for Crohn's disease",
              RX_GLUCOSAMINE="glucosamine", RX_INFERTILITY="medical treatment for female infertility", RX_RHEUMA_BIOLOGICAL="biological medication for rheumatic disease",
              ANTIDEPRESSANTS="antidepressant medication", KELA_DIAB_INSUL_EXMORE="insulin treatment for diabetes", I9_E_DRONE="dronedarone")
assert set(DRUG) == set(NAME_D), sorted(set(DRUG) ^ set(NAME_D))
SYS = json.load(open(H + "suite.json"))[0]["messages"][0]; CELL = {}; RAWHR = {}
for f in glob.glob(E + "*.csv") + glob.glob(ED + "*.csv") + glob.glob(ED + "dx/*.csv"):
    for x in csv.DictReader(open(f)):
        if x["hr_lag"] != "0": continue
        p, o = x["prior_name"], x["outcome_name"]
        if p == o or not ((p in DRUG or p in SEL) and (o in DRUG or o in SEL)): continue
        try: hr, lo, hi, n = float(x["hr"]), float(x["ci_min"]), float(x["ci_max"]), float(x["N"] or 0)
        except ValueError: continue
        RAWHR[(p, o)] = hr
        if not (p in DRUG and o in SEL and 0.02 < hr < 50 and lo > 0 and math.isfinite(hi) and n >= 50): continue
        se = (math.log(hi) - math.log(lo)) / 3.92
        if 0 < se <= 0.5: CELL[(p, o)] = (math.log(hr), se, hr, n)
def nested(u, v): return u.startswith(v) or v.startswith(u) or RAWHR.get((u, v), 1) > 20 or RAWHR.get((v, u), 1) > 20
EPS = sorted(SEL); DR = sorted(DRUG); rng = random.Random(0)
def z(c1, c2): return (abs(c1[0]) - abs(c2[0])) / math.hypot(c1[1], c2[1])
SRC = "FinnGen (about 400,000 adults in Finland whose national hospital, cause-of-death and medication registries are linked to the study)"
ARM = "Cox model with the first use as a time-varying exposure, adjusted for birth year and sex"
def q_within(D): return (f"Medication and disease course in a Finnish biobank. In {SRC}, compare people after their first registered use of {NAME_D[D]} (purchase or "
                         f"reimbursement register) with people who have not used it ({ARM}). For which later diagnosis is the hazard ratio further from 1?")
def q_cross(Y): return (f"Medication and disease course in a Finnish biobank. In {SRC}, consider later diagnoses of {SEL[Y]}. For which of the two medications below is the "
                        f"hazard ratio for {SEL[Y]} (people after their first registered use of the medication, from the purchase or reimbursement register, versus people who "
                        f"have not used it; {ARM}) further from 1?")
def item(form, key, stem, oa, ob, gold, meta):
    u = stem + f"\n\nOptions:\nA. {oa}\nB. {ob}\nC. no clear difference\n\nAnswer (A, B or C):"
    return dict(id=f"ext|find|{form}|" + "|".join(key), set=f"find_{form}", messages=[SYS, dict(role="user", content=u)], n_opt=3, gold=gold, swap=True, core=True, meta=meta)
OUT = []; info = dict(drugs=len(DR), diagnoses=len(EPS), cells=len(CELL), cells_by_drug={d: sum(k[0] == d for k in CELL) for d in DR}, nested_cells=sum(nested(*k) for k in CELL))
both = lambda a, b: sum((d, a) in CELL and (d, b) in CELL for d in DR) >= 2
pairs = [(a, b) for a, b in itertools.combinations(EPS, 2) if not nested(a, b) and both(a, b)]; info["answerable_pairs"] = len(pairs); rng.shuffle(pairs); pairs = pairs[:1500]
for D in DR:
    W = []
    for a, b in pairs:
        if nested(D, a) or nested(D, b) or (D, a) not in CELL or (D, b) not in CELL: continue
        zz = z(CELL[(D, a)], CELL[(D, b)])
        if abs(zz) >= 3: W.append((a, b, 0 if zz > 0 else 1))
    random.Random("w" + D).shuffle(W); info.setdefault("clear_within_by_drug", {})[D] = len(W)
    for a, b, g in W[:200]:
        o = [a, b]; flip = rng.random() < 0.5; o = o[::-1] if flip else o; gold = (1 - g) if flip else g
        OUT.append(item("within", [D, o[0], o[1]], q_within(D), SEL[o[0]], SEL[o[1]], gold, dict(family="FIND", pid=D, a=o[0], b=o[1], clusters=[D], hr=[CELL[(D, o[0])][2], CELL[(D, o[1])][2]])))
C = []
for Y in EPS:
    for d1, d2 in itertools.combinations(DR, 2):
        if nested(d1, d2) or nested(Y, d1) or nested(Y, d2) or (d1, Y) not in CELL or (d2, Y) not in CELL: continue
        zz = z(CELL[(d1, Y)], CELL[(d2, Y)])
        if abs(zz) >= 3: C.append((Y, d1, d2, 0 if zz > 0 else 1))
random.Random("c").shuffle(C); info["clear_cross"] = len(C)
for Y, d1, d2, g in C[:2500]:
    o = [d1, d2]; flip = rng.random() < 0.5; o = o[::-1] if flip else o; gold = (1 - g) if flip else g
    OUT.append(item("cross", [Y, o[0], o[1]], q_cross(Y), NAME_D[o[0]], NAME_D[o[1]], gold, dict(family="FIND", pid=o[0], pid_b=o[1], target=Y, a=o[0], b=o[1], clusters=[o[0], o[1]], hr=[CELL[(o[0], Y)][2], CELL[(o[1], Y)][2]])))
def mixed(form):
    G = collections.defaultdict(set)
    for x in OUT:
        if x["set"] == f"find_{form}": m = x["meta"]; G[tuple(sorted((m["a"], m["b"])))].add([m["a"], m["b"]][x["gold"]])
    return [sum(len(v) == 2 for v in G.values()), len(G)]
info.update(within=sum(x["set"] == "find_within" for x in OUT), cross=sum(x["set"] == "find_cross" for x in OUT), mixed_groups_within=mixed("within"), mixed_groups_cross=mixed("cross"),
            gold_A_share=round(sum(x["gold"] == 0 for x in OUT) / len(OUT), 4), ids_unique=len({x["id"] for x in OUT}) == len(OUT))
json.dump(OUT, open(H + "suite_find.json", "w")); json.dump(info, open(ED + "bank_info.json", "w"), indent=1); print(json.dumps(info, indent=1))
for s in ("find_within", "find_cross"):
    X = [x for x in OUT if x["set"] == s]; r = random.Random(1).sample(X, 3)
    for x in r: print("\n---", x["id"], "| gold", "AB"[x["gold"]], "| HR", [round(h, 2) for h in x["meta"]["hr"]]); print(x["messages"][1]["content"])
