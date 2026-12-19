#!/usr/bin/env python3
"""External cohort, step 2 (2026-12-03): comparison questions whose answers come from FinnGen R10 (e30_finngen_fetch.py), a population no model was trained on.
Cells: hazard ratio of a later endpoint after a prior endpoint (lag 0 = whole follow-up), kept if 0.02 < HR < 50, CI finite, N >= 50 and SE(log HR) <= 0.5
(SE from the 95% CI). Two endpoints count as NESTED (same disease under two definitions) if one code starts with the other or if either HR between them is
above 20; nested endpoints are never paired with each other or used as exposure and outcome of the same question.
Forms (as in UK Biobank C2D):
  fin_within  one prior diagnosis X, two later diagnoses A, B: for which is the HR further from 1?   (groups for the bias-free scores: same A, B, X differs)
  fin_cross   one later diagnosis Y, two prior diagnoses X1, X2: for which is the HR further from 1? (groups: same X1, X2, Y differs)
Only questions with a clear true direction: z = (|log HR_a| - |log HR_b|) / sqrt(se_a^2 + se_b^2), |z| >= 3. A fixed random set of option pairs (seed 0) is
used for every exposure (outcome), so that the same pair recurs and mixed groups exist; at most 2,500 questions per form (seed 0).
Every question keeps the option 'no clear difference' (the format of training) but is scored in forced choice between the two named options.
Output: suite_fin.json (d10_eval.py --suite), ext/finngen_r10/bank_info.json"""
import csv, json, math, os, random, itertools, collections, glob
H = os.path.dirname(os.path.abspath(__file__)) + "/"; E = H + "ext/finngen_r10/"
SEL = dict(l.rstrip("\n").split("\t") for l in open(E + "endpoints_selected.tsv"))
SYS = json.load(open(H + "suite.json"))[0]["messages"][0]
CELL = {}; NAME = dict(SEL)
for f in glob.glob(E + "*.csv"):
    for x in csv.DictReader(open(f)):
        if x["hr_lag"] != "0": continue
        p, o = x["prior_name"], x["outcome_name"]
        if p not in SEL or o not in SEL or p == o: continue
        try: hr, lo, hi, n = float(x["hr"]), float(x["ci_min"]), float(x["ci_max"]), float(x["N"] or 0)
        except ValueError: continue
        if not (0.02 < hr < 50 and lo > 0 and math.isfinite(hi) and n >= 50): continue
        se = (math.log(hi) - math.log(lo)) / 3.92
        if se <= 0.5: CELL[(p, o)] = (math.log(hr), se, hr)
RAWHR = {}
for f in glob.glob(E + "*.csv"):
    for x in csv.DictReader(open(f)):
        if x["hr_lag"] == "0" and x["prior_name"] in SEL and x["outcome_name"] in SEL:
            try: RAWHR[(x["prior_name"], x["outcome_name"])] = float(x["hr"])
            except ValueError: pass
def nested(u, v): return u.startswith(v) or v.startswith(u) or RAWHR.get((u, v), 1) > 20 or RAWHR.get((v, u), 1) > 20
EPS = sorted(SEL); rng = random.Random(0)
def z(c1, c2): return (abs(c1[0]) - abs(c2[0])) / math.hypot(c1[1], c2[1])
def name(e): return NAME[e]
SRC = "FinnGen (about 400,000 adults in Finland whose national hospital, cause-of-death and medication registries are linked to the study)"
def q_within(X, A, B):
    return (f"Disease course in a Finnish biobank. In {SRC}, compare people after a first diagnosis of {name(X)} with people who have not had it (Cox model with "
            f"{name(X)} as a time-varying exposure, adjusted for birth year and sex). For which later diagnosis is the hazard ratio further from 1?")
def q_cross(Y, X1, X2):
    return (f"Disease course in a Finnish biobank. In {SRC}, consider later diagnoses of {name(Y)}. For which of the two earlier diagnoses below is the hazard "
            f"ratio for {name(Y)} (people after a first diagnosis of the earlier condition versus people who have not had it; Cox model with the earlier condition "
            f"as a time-varying exposure, adjusted for birth year and sex) further from 1?")
def item(form, key, stem, oa, ob, gold, meta):
    u = stem + f"\n\nOptions:\nA. {oa}\nB. {ob}\nC. no clear difference\n\nAnswer (A, B or C):"
    return dict(id=f"ext|fin|{form}|" + "|".join(key), set=f"fin_{form}", messages=[SYS, dict(role="user", content=u)], n_opt=3, gold=gold, swap=True, core=True, meta=meta)
OUT = []; info = dict(endpoints=len(SEL), cells=len(CELL))
# one prior, two outcomes
pairs = [(a, b) for a, b in itertools.combinations(EPS, 2) if not nested(a, b)]; rng.shuffle(pairs); pairs = pairs[:1500]
W = []
for X in EPS:
    for a, b in pairs:
        if nested(X, a) or nested(X, b) or (X, a) not in CELL or (X, b) not in CELL: continue
        zz = z(CELL[(X, a)], CELL[(X, b)])
        if abs(zz) >= 3: W.append((X, a, b, 0 if zz > 0 else 1))
rng.shuffle(W); W = W[:2500]
for X, a, b, g in W:
    o = [a, b]; flip = rng.random() < 0.5; o = o[::-1] if flip else o; gold = (1 - g) if flip else g
    OUT.append(item("within", [X, o[0], o[1]], q_within(X, a, b), name(o[0]), name(o[1]), gold,
                    dict(family="FIN", pid=X, a=o[0], b=o[1], clusters=[X], hr=[CELL[(X, o[0])][2], CELL[(X, o[1])][2]])))
# one outcome, two priors
pairs2 = [(a, b) for a, b in itertools.combinations(EPS, 2) if not nested(a, b)]; rng.shuffle(pairs2); pairs2 = pairs2[:1500]
C = []
for Y in EPS:
    for x1, x2 in pairs2:
        if nested(Y, x1) or nested(Y, x2) or (x1, Y) not in CELL or (x2, Y) not in CELL: continue
        zz = z(CELL[(x1, Y)], CELL[(x2, Y)])
        if abs(zz) >= 3: C.append((Y, x1, x2, 0 if zz > 0 else 1))
rng.shuffle(C); C = C[:2500]
for Y, x1, x2, g in C:
    o = [x1, x2]; flip = rng.random() < 0.5; o = o[::-1] if flip else o; gold = (1 - g) if flip else g
    OUT.append(item("cross", [Y, o[0], o[1]], q_cross(Y, x1, x2), name(o[0]), name(o[1]), gold,
                    dict(family="FIN", pid=o[0], pid_b=o[1], target=Y, a=o[0], b=o[1], clusters=[o[0], o[1]], hr=[CELL[(o[0], Y)][2], CELL[(o[1], Y)][2]])))
ids = [x["id"] for x in OUT]; assert len(ids) == len(set(ids))
def mixed(form):
    G = collections.defaultdict(set)
    for x in OUT:
        if x["set"] != f"fin_{form}": continue
        m = x["meta"]; k = tuple(sorted((m["pid"], m["pid_b"]))) if "pid_b" in m else tuple(sorted((m["a"], m["b"])))
        G[k].add([m["pid"], m["pid_b"]][x["gold"]] if "pid_b" in m else [m["a"], m["b"]][x["gold"]])
    return sum(len(v) == 2 for v in G.values()), len(G)
info.update(within=sum(x["set"] == "fin_within" for x in OUT), cross=sum(x["set"] == "fin_cross" for x in OUT), mixed_groups_within=mixed("within"), mixed_groups_cross=mixed("cross"),
            gold_A_share=sum(x["gold"] == 0 for x in OUT) / len(OUT))
json.dump(OUT, open(H + "suite_fin.json", "w")); json.dump(info, open(E + "bank_info.json", "w"), indent=1); print(info); print(OUT[0]["messages"][1]["content"]); print(OUT[-1]["messages"][1]["content"])
