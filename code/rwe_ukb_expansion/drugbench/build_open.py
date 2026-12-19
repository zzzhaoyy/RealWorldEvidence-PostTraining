#!/usr/bin/env python3
"""Open-ended reasoning test whose every commitment can be checked against a public cohort table (2026-12-17).
Evidence = FinnGen R10 hazard ratios from the public Risteys pages (the cells of e31_finngen_bank.py for disease exposures and of e35_finngen_drug_bank.py for
medication exposures; same filters, same nesting rule). No model was trained on FinnGen. Real data only, aggregates only.
Three forms. In every form the model writes free text, and the part that is scored is a commitment that the table can confirm or contradict.
  shortlist   one exposure (a medication or a diagnosis) and 16 numbered later diagnoses drawn from its cells. The model writes a short assessment and ends with
              HIGHEST: four numbers / LOWEST: four numbers. 'reason' variant = with the assessment, 'direct' variant = the two lines only.
              Score = share of (highest, lowest) pairs that the table orders the same way (a random answer scores 50). Top-four overlap is reported next to it.
  recall      one exposure, no list. 'Name the five later diagnoses whose risk rises most, one line each with a reason.' Named diagnoses are matched to registry
              endpoint names by the fixed rule in score_open.py. Scores = share of named diagnoses that can be checked, and for those the percentile of their
              hazard ratio among all cells of the exposure (a random endpoint scores 50) and the share whose hazard ratio is reliably above 1.
  explain     pair questions of the two FinnGen banks (which of two later diagnoses has the hazard ratio further from 1). 'reason' variant = explain in at most
              80 words, then 'ANSWER: A / B / C'. 'direct' variant = the letter only, read at the answer position. Score = accuracy (gold is always A or B).
Selection is seeded (seed 0) and uses no model output.
PRE-SPECIFIED before any run: models = the untrained model and the post-trained models of the benchmark sweep (joint, all designs, full pool, permuted answers).
Primary per form = 'reason' variant, trained minus untrained, interval over exposure clusters. An answer that cannot be parsed counts as chance in shortlist (50)
and as wrong in explain. My expectation (a guess): the adapters were trained to reply with one letter, so the direct variants gain 5 to 15 points and the
'reason' variants gain less than half of that; free recall shows no clear change.
Output: suite_open.json (db_eval.py --suite), out/open_info.json"""
import csv, json, math, os, random, glob, collections
H = os.path.dirname(os.path.abspath(__file__)) + "/"; DS = H + "../downstream/"; E = DS + "ext/finngen_r10/"; ED = DS + "ext/finngen_r10_drug/"
SEL0 = {k: v.strip(" ,") for k, v in (l.rstrip("\n").split("\t") for l in open(E + "endpoints_selected.tsv"))}
SELX = dict(SEL0); SELX.update({k: v.strip(" ,") for k, v in (l.rstrip("\n").split("\t") for l in open(ED + "dx_added.tsv"))})
NAME_D = dict(RX_STATIN="statin medication", RX_ANTIHYP="antihypertensive medication", RX_CODEINE_TRAMADOL="codeine or tramadol", RX_PARACETAMOL_NSAID="paracetamol or NSAID medication",
              RX_N05C="hypnotics and sedatives", RX_CROHN_1STLINE="first-line medication for Crohn's disease", RX_CROHN_2NDLINE="second-line medication for Crohn's disease",
              RX_GLUCOSAMINE="glucosamine", RX_INFERTILITY="medical treatment for female infertility", RX_RHEUMA_BIOLOGICAL="biological medication for rheumatic disease",
              ANTIDEPRESSANTS="antidepressant medication", KELA_DIAB_INSUL_EXMORE="insulin treatment for diabetes", I9_E_DRONE="dronedarone")
CELL = {}; RAW = {}
for f in glob.glob(E + "*.csv") + glob.glob(ED + "*.csv") + glob.glob(ED + "dx/*.csv"):
    for x in csv.DictReader(open(f)):
        if x["hr_lag"] != "0": continue
        p, o = x["prior_name"], x["outcome_name"]
        if p == o: continue
        try: hr, lo, hi, n = float(x["hr"]), float(x["ci_min"]), float(x["ci_max"]), float(x["N"] or 0)
        except ValueError: continue
        RAW[(p, o)] = hr
        ok = (p in NAME_D and o in SELX) or (p in SEL0 and o in SEL0)          # medication -> any of the 240 diagnoses, diagnosis -> the 185 of the disease bank
        if not (ok and 0.02 < hr < 50 and lo > 0 and math.isfinite(hi) and n >= 50): continue
        se = (math.log(hi) - math.log(lo)) / 3.92
        if 0 < se <= 0.5: CELL[(p, o)] = (math.log(hr), se)
def nested(u, v): return u.startswith(v) or v.startswith(u) or RAW.get((u, v), 1) > 20 or RAW.get((v, u), 1) > 20
BY = collections.defaultdict(dict)
for (p, o), c in CELL.items():
    if not nested(p, o): BY[p][o] = c
SRC = "FinnGen (about 400,000 adults in Finland whose national hospital, cause-of-death and medication registries are linked to the study)"
def stem(X):
    if X in NAME_D: return (f"Medication and disease course in a Finnish biobank. In {SRC}, compare people after their first registered use of {NAME_D[X]} (purchase or reimbursement "
                            f"register) with people who have not used it (Cox model with the first use as a time-varying exposure, adjusted for birth year and sex).")
    return (f"Disease course in a Finnish biobank. In {SRC}, compare people after a first diagnosis of {SEL0[X]} with people who have not had it (Cox model with "
            f"{SEL0[X]} as a time-varying exposure, adjusted for birth year and sex).")
S = []; rng = random.Random(0); K = 16; TOP = 4
def add(task, uid, user, mode, gold, meta, labels=None, max_new=0, scorer=""):
    S.append(dict(id=f"Open|{task}|{uid}", bench="Open evidence test (FinnGen)", task=task, mode=mode, user=user, labels=labels, gold=gold, scorer=scorer, meta=meta, max_new=max_new))
drugs = sorted(x for x in BY if x in NAME_D and len(BY[x]) >= K); dis = sorted(x for x in BY if x in SEL0 and len(BY[x]) >= 30)
dis_s = sorted(rng.sample(dis, min(150, len(dis))))
# ---- shortlist
for X, reps in [(d, 8) for d in drugs] + [(d, 1) for d in dis_s]:
    for r in range(reps):
        c = rng.sample(sorted(BY[X]), K); lst = "\n".join(f"{i + 1}. {SELX[o]}" for i, o in enumerate(c)); meta = dict(cluster=X, kind="medication" if X in NAME_D else "diagnosis", cand=c, loghr=[BY[X][o][0] for o in c], se=[BY[X][o][1] for o in c])
        q = stem(X) + f" Below are {K} later diagnoses.\n\n{lst}\n\n"
        end = (f"HIGHEST: the numbers of the {TOP} diagnoses with the highest hazard ratio, separated by commas\nLOWEST: the numbers of the {TOP} diagnoses with the lowest hazard ratio, separated by commas")
        add("shortlist/reason", f"{X}|{r}", q + "Write a short assessment (at most 100 words) of which of these diagnoses you expect to be raised most after the exposure and which least, and why. Then finish with exactly two lines in this form:\n" + end, "gen", None, meta, max_new=260, scorer="open_shortlist")
        add("shortlist/direct", f"{X}|{r}", q + "Reply with exactly two lines in this form and nothing else:\n" + end, "gen", None, meta, max_new=40, scorer="open_shortlist")
# ---- recall
for X in drugs + dis_s:
    ex = "the first use" if X in NAME_D else "the first diagnosis"
    add("recall", X, stem(X) + f" Name the five later diagnoses whose risk rises most after {ex} (the highest hazard ratios). Give exactly five numbered lines in the form\n1. <diagnosis>: <reason in at most 15 words>",
        "gen", None, dict(cluster=X, kind="medication" if X in NAME_D else "diagnosis", cells={o: list(c) for o, c in BY[X].items()}), max_new=220, scorer="open_recall")
# ---- explain: pair questions of the two public FinnGen banks
for f, st, n in ((DS + "suite_find.json", "find_within", 300), (DS + "suite_fin.json", "fin_within", 300)):
    L = [x for x in json.load(open(f)) if x["set"] == st]; L = rng.sample(sorted(L, key=lambda x: x["id"]), n)
    for x in L:
        u = x["messages"][1]["content"]; assert u.endswith("Answer (A, B or C):"); u = u[:-len("Answer (A, B or C):")].rstrip(); meta = dict(cluster=x["meta"]["pid"], kind="medication" if st == "find_within" else "diagnosis", src=x["id"])
        add("explain/reason", x["id"], u + "\n\nFirst explain your reasoning in at most 80 words. Then give your final answer on the last line in the form 'ANSWER: A', 'ANSWER: B' or 'ANSWER: C'.", "gen", x["gold"], meta, max_new=200, scorer="open_answer_letter")
        add("explain/direct", x["id"], u + "\n\nReply with ONLY the letter of the option.", "letter", x["gold"], meta, labels=["A", "B", "C"], scorer="acc")
assert len({x["id"] for x in S}) == len(S)
json.dump(S, open(H + "suite_open.json", "w"))
info = dict(items=len(S), by_task=dict(collections.Counter(x["task"] for x in S)), medications=len(drugs), diagnoses_with_30_cells=len(dis), diagnoses_used=len(dis_s), cells=len(CELL),
            share_cells_reliably_above_1={k: round(sum(c[0] - 1.96 * c[1] > 0 for X in L for c in BY[X].values()) / sum(len(BY[X]) for X in L), 3) for k, L in (("medication", drugs), ("diagnosis", dis_s))},
            cells_per_exposure={k: round(sum(len(BY[X]) for X in L) / len(L), 1) for k, L in (("medication", drugs), ("diagnosis", dis_s))})
os.makedirs(H + "out", exist_ok=True); json.dump(info, open(H + "out/open_info.json", "w"), indent=1); print(json.dumps(info, indent=1))
for t in ("shortlist/reason", "recall", "explain/reason"): x = [y for y in S if y["task"] == t][0]; print("\n=====", t, "\n" + x["user"][:1500])
