#!/usr/bin/env python3
"""Context questions: the answer depends on WHICH PEOPLE of the cohort are asked about, and every answer is a verdict of the UK Biobank held-out regions (2026-12-18).

Feedback 2026-12-18 on the first multi-hop bank: the chains carry too little context. The strength of this project is cohort-specific knowledge, so a
question should (1) fix a group of people of the cohort and have an answer that changes with that group, and (2) ask whether UK Biobank itself shows the evidence.
Real data only, aggregates only. This script reads cached estimates (the subgroup grids of discovery/subgroup/s10_grid.py and the judge's caches); it runs no query.

EVIDENCE  one cell = one effect of an entity on a target INSIDE one group of people (13 grouping variables: sex, age 60, current smoking, obesity, diabetes,
          statin, blood-pressure medication, prior atherosclerotic CVD, CKD, hypertension, hs-CRP 2 mg/L, coronary polygenic score, APOE e4), with its estimate
          and standard error in both held-out regions. All rules are those of dv_spec.verdict.
  strongest of several targets inside a group   every other target loses the contrast verdict (as in r50_questions.py)
  stronger group for one effect                 the effect-modification verdict (as in subgroup/s20_questions.py)
  evidence inside a group                       'shown' = the single-effect verdict is up or down (at least the margin, |z| >= 3.5, same sign in both regions),
                                                'not shown' = the effect is bounded inside the margin, anything else is undecided and never asked
FORMS (the type of a question is form | effect family | grouping variable)
  PAIR FORMS. One question names an entity and ONE group of people and asks what holds INSIDE that group. Every question has a twin: the same question in the
  other group of the same grouping variable, with a DIFFERENT verified answer. An answer that ignores the group is right on at most one question of a pair
  (group-blind: at most 50 on items, 0 on pairs; pair score = both right).
    pick3   which of three targets has the strongest effect inside the group (three letters)
    cmp     which of two targets has the stronger effect inside the group, or no clear difference (the three-option format of the training questions)
    size    disease course only: is the rate ratio inside the group above 2, between 1.2 and 2, or not clearly raised (the rule of e10_effect_questions.py)
    evid    does the cohort show the effect inside the group, or bound it inside the margin (two letters). The twin has the other answer by construction.
  where    one effect, both groups named: does the cohort show it in both groups, only in the first, only in the second (three letters). All 'only one group'
           cases are kept and the same number of 'both' cases is drawn by a fixed hash order, so the commonest answer is 50.
  CHAINS   two steps, the bridge is a GROUP OF PEOPLE. Step 1: in which of the two groups is a first effect of the entity stronger (not named; the
           effect-modification verdict). Step 2: a pair-form question about 'the group of step 1'. The two groups lead to different answers, so the answer
           names the group. Half of the chains of each kind have the first-named (higher-risk) group as the bridge and half the second (fixed hash order), so a
           rule that always takes the usual group scores 50 when it is given the true second step.  chain_pick3 / chain_cmp / chain_size / chain_evid
  hop      step 1 of every chain asked alone (step 2 alone is the pair-form question itself, in both groups)
  open     the chain without letters: the model writes the group and the answer in free text (pick3 and cmp chains)
ENTITY SPLIT  bank 'held': the entity is a validation or test entity and no training entity is named. bank 'train': training entities only (for later training).
Grouping variables of the second set (statin ... APOE e4) were never in any training question; the first five were, for training entities.
Output: multihop/suite_cx.json (format of drugbench/db_eval.py), multihop/suite_cx_train.json, multihop/out/cx_info.json; cache of the cells out/cx_cells.json (mode 600)
Usage: python cx10_build.py"""
import collections, hashlib, itertools, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; sys.path.insert(0, D); import dv_spec as S
T2 = json.load(open(D + "out/rl/table2.json")); GENE = json.load(open(D + "out/rl/gene.json")); J = D + "out/judge/"; LET = "ABCD"
CAP_PICK, CAP_CMP, CAP_SIZE, CAP_EVID = 3, 4, 4, 4           # pairs per entity, family and grouping variable
GROUP = {"sex": ("men", "women"), "age": ("people aged 60 or older at baseline", "people younger than 60 at baseline"), "smoking": ("current smokers", "people who do not currently smoke"),
         "obesity": ("people with obesity (BMI of 30 or more)", "people without obesity (BMI below 30)"), "diabetes": ("people with diabetes at baseline", "people without diabetes at baseline"),
         "statin": ("people taking a statin at baseline", "people not taking a statin at baseline"), "bpmed": ("people taking blood-pressure medication at baseline", "people not taking blood-pressure medication at baseline"),
         "ascvd": ("people with atherosclerotic cardiovascular disease at baseline", "people without atherosclerotic cardiovascular disease at baseline"),
         "ckd": ("people with chronic kidney disease at baseline", "people without chronic kidney disease at baseline"), "htn": ("people with hypertension on record", "people without hypertension on record"),
         "crp": ("people with hs-CRP of 2 mg/L or more", "people with hs-CRP below 2 mg/L"), "prs": ("people in the top third of a coronary polygenic score", "people in the lower two thirds of that score"),
         "apoe4": ("carriers of the APOE epsilon-4 allele (rs429358)", "non-carriers of the APOE epsilon-4 allele")}          # the wording of subgroup/s20_questions.py
SET1 = ("sex", "age", "smoking", "obesity", "diabetes")
COHORT = "a UK population cohort of about 500,000 middle-aged adults with linked hospital and primary-care records"
TAIL = " No data are available. Answer from your knowledge of what this kind of cohort shows."
def hsh(s): return hashlib.blake2b(s.encode(), digest_size=6).hexdigest()
def held(fold, e):
    f = J + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
    if not os.path.exists(f): return None
    x = json.load(open(f))["x"]; return tuple(x) if x else None
# ---------------------------------------------------------------- cells: (pid, fam, target, mod) -> the two group estimates in H1 and H2
CF = HERE + "out/cx_cells.json"
if os.path.exists(CF): CELLS = json.load(open(CF))
else:
    CELLS = []
    for d in ("out/subgroup/", "out/subgroup_v2/"):
        G = json.load(open(D + d + "grid.json"))
        for pid in sorted(G):
            for c in G[pid]:
                A, B = c["claim"]["A"], c["claim"]["B"]; h = [[held(f, e) for f in ("H1", "H2")] for e in (A, B)]
                if any(v is None for g in h for v in g): continue
                CELLS.append(dict(pid=pid, fam=c["fam"], target=c["target"], mod=c["mod"], E=[A, B], h=h))
    json.dump(CELLS, open(CF, "w")); os.chmod(CF, 0o600)
C = {(c["pid"], c["fam"], c["target"], c["mod"]): c for c in CELLS}
BY = collections.defaultdict(list)
for k in C: BY[(k[0], k[1], k[3])].append(k[2])
def fold(c, g): return {"H1": tuple(c["h"][g][0]), "H2": tuple(c["h"][g][1])}
_s = {}
def stronger(ka, kb, g):
    """inside group g of the same entity and grouping variable: 1 if target a clearly has the stronger effect than target b, -1 the reverse, 0 not clear"""
    if (ka, kb, g) not in _s:
        a, b = C[ka], C[kb]; fa, fb = fold(a, g), fold(b, g); v = S.verdict(dict(form="contrast", A=a["E"][g], B=b["E"][g]), {f: [fa[f], fb[f]] for f in ("H1", "H2")})[0]
        r = 1 if v == 0 else (-1 if v == 1 else 0); _s[(ka, kb, g)] = r; _s[(kb, ka, g)] = -r
    return _s[(ka, kb, g)]
def winner(keys, g):
    for k in keys:
        if all(stronger(k, m, g) == 1 for m in keys if m != k): return k
    return None
def modification(k):
    """0 = the effect is clearly stronger in the first-named group, 1 = in the second, 2 = no clear difference, None = undecided"""
    c = C[k]; v = S.verdict(dict(form="contrast", A=c["E"][0], B=c["E"][1]), {f: [fold(c, 0)[f], fold(c, 1)[f]] for f in ("H1", "H2")})[0]; return v if v in (0, 1, 2) else None
def shown(k, g):
    """True = the cohort shows the effect inside group g, False = it bounds the effect inside the margin, None = undecided"""
    c = C[k]; f = fold(c, g); v = S.verdict(dict(form="effect", E=c["E"][g]), {x: [f[x]] for x in ("H1", "H2")})[0]; return True if v in (0, 1) else (False if v == 2 else None)
# ---------------------------------------------------------------- wording
def ent(pid): x = T2[pid]; return (f"the genetic variant {x['entity']}" + (f" (gene {GENE[x['entity']]})" if GENE.get(x["entity"]) else "")) if x["kind"] == "gene" else (f"the drug class {x['entity']}" if x["kind"] == "drug" else f"the condition {x['entity']}")
def tshow(fam, t): return f"{t} (gene {GENE[t]})" if fam == "G2C" and GENE.get(t) else t
USE = {"C2D": "Clinical outcome", "C2B": "Clinical outcome", "B2C": "Clinical outcome", "G2B": "Target discovery", "G2D": "Target discovery", "G2C": "Target discovery", "R2B": "Drug response"}
# the effect of an entity on ONE target (for the effect-modification and evidence steps)
ONE = {"G2B": lambda p, t: f"each extra copy of the counted allele of {ent(p)} shifts the baseline biomarker {t} (per-allele difference in SD units)",
       "G2D": lambda p, t: f"each extra copy of the counted allele of {ent(p)} changes the odds of having the condition {t} (per-allele odds ratio)",
       "C2D": lambda p, t: f"adults who already had {ent(p)} at baseline, compared with adults who had not, have a different rate of a NEW diagnosis of {t} after baseline (age- and sex-standardised rate ratio)",
       "C2B": lambda p, t: f"adults with a history of {ent(p)} differ from adults without it on the measurement {t} (standardised mean difference; a name ending in _pslope6 is the yearly trend of that measurement in primary care)",
       "B2C": lambda p, t: f"the baseline biomarker {t} predicts new diagnoses of {ent(p)} after baseline (hazard ratio per SD, adjusted for age and sex)",
       "G2C": lambda p, t: f"the variant {tshow('G2C', t)} is tied to {ent(p)} (per-allele odds ratio of the condition)",
       "R2B": lambda p, t: f"the primary-care measurement {t} changes after the first prescription in first-time starters of {ent(p)}, relative to matched people who did not start the drug (in SD units)"}
# the choice among several targets (for the pick step); {G} = the group of people
PICK = {"G2B": lambda p: f"each extra copy of the counted allele of {ent(p)} shifts baseline biomarkers. Inside {{G}}, on which of the biomarkers below is the per-allele effect largest in absolute size (in SD units)?",
        "G2D": lambda p: f"each extra copy of the counted allele of {ent(p)} changes the odds of having a condition. Inside {{G}}, with which of the conditions below is the variant tied most strongly (per-allele odds ratio furthest from 1)?",
        "C2D": lambda p: f"compare adults who already had {ent(p)} at baseline with adults who had not. Inside {{G}}, for which of the NEW diagnoses below is the age- and sex-standardised rate ratio furthest from 1?",
        "C2B": lambda p: f"compare adults with a history of {ent(p)} with adults without it. Inside {{G}}, which of the measurements below differs most between the two (standardised mean difference, absolute size)? A name ending in _pslope6 is the yearly trend of that measurement in primary care.",
        "B2C": lambda p: f"consider new diagnoses of {ent(p)} after baseline. Inside {{G}}, which of the baseline biomarkers below predicts them most strongly (hazard ratio per SD furthest from 1, adjusted for age and sex)?",
        "G2C": lambda p: f"consider {ent(p)}. Inside {{G}}, which of the genetic variants below is tied to it most strongly (per-allele odds ratio furthest from 1)?",
        "R2B": lambda p: f"consider first-time starters of {ent(p)}. Inside {{G}}, which of the primary-care measurements below changes most after the first prescription, relative to matched people who did not start the drug (in SD units, absolute size)?"}
def cap1(s): return s[0].upper() + s[1:]
def head(fam, kind): return f"{USE[fam]} in a named group of people. {kind} in {COHORT}." + TAIL
def mc(stem, options, tail="Answer (one letter):"): return stem + "\n\nOptions:\n" + "\n".join(f"{LET[i]}. {o}" for i, o in enumerate(options)) + "\n\n" + tail
def order(key, names): return sorted(names, key=lambda n: hsh(key + "|" + n))
base = dict(bench="Context questions (UK Biobank)", scorer="acc", max_new=0, mode="letter")
def meta_of(pid, fam, mod, form, **kw):
    x = T2[pid]; return dict(cohort="ukb", bank=("train" if x["split"] == "train" else "held"), split=x["split"], start=x["entity"], cluster=x["cluster"], kind=x["kind"], fam=fam, mod=mod, mod_set=(1 if mod in SET1 else 2), use=USE[fam], form=form, type=f"{form}|{fam}|{mod}", **kw)
def allowed(pid, t):
    own = [p + t for p in ("C_", "G_", "R_") if p + t in T2]; tr = T2[pid]["split"] == "train"
    return all((T2[p]["split"] == "train") == tr for p in own)
SIZE_OPT = ["more than twice as high (rate ratio above 2)", "raised, but less than twice as high (rate ratio between 1.2 and 2)", "not clearly raised (rate ratio below 1.2)"]; EVID_OPT = ["the cohort shows it", "the cohort does not show it"]
LOG2 = __import__("math").log(2.0)
def band(k, g):
    """C2D size band inside group g (rule of e10_effect_questions.py): 0 above 2, 1 between 1.2 and 2, 2 not clearly raised, None undecided"""
    c = C[k]; f = fold(c, g); v, d, s = S.verdict(dict(form="effect", E=c["E"][g]), {x: [f[x]] for x in ("H1", "H2")})
    if v == 2: return 2
    if v == 0 and d - 1.96 * s > LOG2 and f["H1"][0] > LOG2 and f["H2"][0] > LOG2: return 0
    if v == 0 and d + 1.96 * s < LOG2: return 1
    return None
def versus(ka, kb, g):
    """two targets inside group g: 0 a stronger, 1 b stronger, 2 no clear difference, None undecided"""
    a, b = C[ka], C[kb]; fa, fb = fold(a, g), fold(b, g); v = S.verdict(dict(form="contrast", A=a["E"][g], B=b["E"][g]), {f: [fa[f], fb[f]] for f in ("H1", "H2")})[0]; return v if v in (0, 1, 2) else None
SHOWN = " (an effect of at least the smallest size that counts, found in both halves of the data)"
SIZE_Q = lambda p, t: f"compare adults who already had {ent(p)} at baseline with adults who had not. Inside {{G}}, how does the age- and sex-standardised rate of a NEW diagnosis of {t} after baseline compare between the two?"
EVID_Q = lambda fam, p, t: f"the effect: {ONE[fam](p, t)}. Inside {{G}}, does the cohort show this effect" + SHOWN + "?"
OBJ = []            # pair-form questions: dict(form, pid, fam, mod, key, stem (with {G}), options, names, gold = [answer index in group 0, in group 1], targets)
for (pid, fam, mod), ts in sorted(BY.items()):
    ts = sorted(t for t in ts if allowed(pid, t)); rng = random.Random(f"cx|{pid}|{fam}|{mod}"); K4 = lambda t: (pid, fam, t, mod)
    def add(form, key, stem, shown_opts, names, gold, targets): OBJ.append(dict(form=form, pid=pid, fam=fam, mod=mod, key=f"{pid}|{fam}|{mod}|{key}", stem=stem, options=shown_opts, names=names, gold=gold, targets=list(targets)))
    # pick3
    trios = list(itertools.combinations(ts, 3)); rng.shuffle(trios); n = 0; used = set()
    for trio in trios[:4000]:
        if n >= CAP_PICK: break
        ks = [K4(t) for t in trio]; w0, w1 = winner(ks, 0), winner(ks, 1)
        if w0 is None or w1 is None or w0 == w1 or (w0[2], w1[2]) in used: continue
        used.add((w0[2], w1[2])); o = order(f"{pid}|{fam}|{mod}|{trio}", trio); add("pick3", "+".join(sorted(trio)), PICK[fam](pid), [tshow(fam, t) for t in o], o, [o.index(w0[2]), o.index(w1[2])], trio); n += 1
    # cmp: two targets, the verdict differs between the groups. True reversals first, then 'one group only'
    cand = []
    for a, b in itertools.combinations(ts, 2):
        v0, v1 = versus(K4(a), K4(b), 0), versus(K4(a), K4(b), 1)
        if v0 is None or v1 is None or v0 == v1: continue
        cand.append((0 if 2 not in (v0, v1) else 1, hsh(f"{pid}|{fam}|{mod}|{a}|{b}"), a, b, v0, v1))
    per_t = collections.Counter(); n = 0
    for _, _, a, b, v0, v1 in sorted(cand):
        if n >= CAP_CMP: break
        if per_t[a] >= 2 or per_t[b] >= 2: continue
        per_t[a] += 1; per_t[b] += 1; o = order(f"{pid}|{fam}|{mod}|{a}|{b}", [a, b]); gi = lambda v: 2 if v == 2 else o.index((a, b)[v])
        add("cmp", f"{a}+{b}", PICK[fam](pid), [tshow(fam, t) for t in o] + ["no clear difference"], o + ["no clear difference"], [gi(v0), gi(v1)], (a, b)); n += 1
    # size (disease course) and evid
    n = 0
    for t in order(f"size|{pid}|{mod}", ts) if fam == "C2D" else []:
        if n >= CAP_SIZE: break
        b0, b1 = band(K4(t), 0), band(K4(t), 1)
        if b0 is None or b1 is None or b0 == b1: continue
        add("size", t, SIZE_Q(pid, t), SIZE_OPT, SIZE_OPT, [b0, b1], (t,)); n += 1
    n = 0
    for t in order(f"evid|{pid}|{fam}|{mod}", ts):
        if n >= CAP_EVID: break
        s0, s1 = shown(K4(t), 0), shown(K4(t), 1)
        if s0 is None or s1 is None or s0 == s1: continue
        add("evid", t, EVID_Q(fam, pid, t), EVID_OPT, EVID_OPT, [0 if s0 else 1, 0 if s1 else 1], (t,)); n += 1
OUT = []; info = collections.Counter()
def q_item(o, g):
    stem = head(o["fam"], "One finding") + "\n\n" + cap1(o["stem"].format(G=GROUP[o["mod"]][g]))
    return dict(base, id=f"cx|{o['form']}|{o['key']}|g{g}", task=f"cx/{o['form']}", labels=list(LET[:len(o["options"])]), user=mc(stem, o["options"]), gold=o["gold"][g],
                meta=meta_of(o["pid"], o["fam"], o["mod"], o["form"], group=g, pair=f"{o['form']}|{o['key']}", names=o["names"], gold_name=o["names"][o["gold"][g]], twin_gold=o["names"][o["gold"][1 - g]]))
for o in OBJ:
    OUT += [q_item(o, 0), q_item(o, 1)]; info[f"{o['form']} pairs"] += 1
# ---- where: all 'only one group' cases and as many 'both' cases
W = []
for k in sorted(C):
    pid, fam, t, mod = k
    if not allowed(pid, t): continue
    s0, s1 = shown(k, 0), shown(k, 1)
    if s0 is None or s1 is None or not (s0 or s1): continue
    W.append((k, 0 if (s0 and s1) else (1 if s0 else 2)))
for bank_train in (False, True):
    one = [w for w in W if w[1] != 0 and (T2[w[0][0]]["split"] == "train") == bank_train]; both = sorted((w for w in W if w[1] == 0 and (T2[w[0][0]]["split"] == "train") == bank_train), key=lambda w: hsh("where|" + "|".join(w[0])))[:len(one)]
    for (pid, fam, t, mod), gold in one + both:
        g1, g2 = GROUP[mod]; stem = head(fam, "Where the evidence is") + f"\n\nThe effect: {ONE[fam](pid, t)}. Consider it separately inside two groups of the cohort: {g1}, and {g2}. In which of them does the cohort show this effect" + SHOWN + "?"
        OUT.append(dict(base, id=f"cx|where|{pid}|{fam}|{t}|{mod}", task="cx/where", labels=list(LET[:3]), user=mc(stem, ["in both groups", f"only in {g1}", f"only in {g2}"]), gold=gold, meta=meta_of(pid, fam, mod, "where", target=t))); info[f"where gold {gold}"] += 1
# ---- chains whose bridge is a group of people
MODV = {}
def lead_of(o):
    """a first effect of the same entity, family and grouping variable with a clear stronger group, not one of the targets of the second step (fixed hash order)"""
    ts = [t for t in BY[(o["pid"], o["fam"], o["mod"])] if allowed(o["pid"], t) and t not in o["targets"]]
    for t in order("lead|" + o["key"], ts):
        k = (o["pid"], o["fam"], t, o["mod"])
        if k not in MODV: MODV[k] = modification(k)
        if MODV[k] in (0, 1): return t, MODV[k]
    return None
for o in OBJ:
    r = lead_of(o)
    if not r: continue
    t, g = r; g1, g2 = GROUP[o["mod"]]; cid = f"{o['form']}|{o['key']}|lead|{t}"; form = "chain_" + o["form"]
    step1 = f"Step 1. A first effect: {ONE[o['fam']](o['pid'], t)}. This effect is stronger in one of two groups of the cohort: {g1}, or {g2}. Keep that group in mind without naming it."
    step2 = "Step 2. " + cap1(o["stem"].format(G="the group of step 1"))
    m = meta_of(o["pid"], o["fam"], o["mod"], form, lead=t, bridge=g, names=o["names"], gold_name=o["names"][o["gold"][g]], other_name=o["names"][o["gold"][1 - g]], pair=f"{o['form']}|{o['key']}", chain=cid)
    OUT.append(dict(base, id=f"cx|chain|{cid}", task=f"cx/{form}", labels=list(LET[:len(o["options"])]), user=mc(head(o["fam"], "A chain of two findings") + "\n\n" + step1 + "\n" + step2, o["options"]), gold=o["gold"][g], meta=m))
    stem = head(o["fam"], "One finding") + f"\n\nThe effect: {ONE[o['fam']](o['pid'], t)}. In which of the two groups of people below is this effect stronger?"
    OUT.append(dict(base, id=f"cx|hop|{cid}", task=f"cx/{form}_hop1", labels=list(LET[:2]), user=mc(stem, [g1, g2]), gold=g, meta=dict(m, form="hop", of=form)))
    if o["form"] in ("pick3", "cmp"):
        fmt = "\n\nReply with exactly these lines and nothing else:\nGroup: <the group of step 1, in the words used above>\nAnswer: <one of the choices>"
        OUT.append(dict(base, id=f"cx|open|{cid}", task="cx/open", mode="gen", labels=None, scorer="cx_open", max_new=48, gold=None,
                        user=head(o["fam"], "A chain of two findings") + "\n\n" + step1 + "\n" + step2 + " The choices are: " + "; ".join(o["options"]) + "." + fmt, meta=dict(m, form="open", of=form)))
    info[f"{form} before balance, bridge = group {g + 1}"] += 1
# ---------------------------------------------------------------- balance the chains: as many with the first-named group as the bridge as with the second
keep = set()
for form in sorted({x["meta"]["form"] for x in OUT if x["meta"]["form"].startswith("chain_")}):
    for bank in ("held", "train"):
        ch = [x for x in OUT if x["meta"]["form"] == form and x["meta"]["bank"] == bank]
        A = sorted((x for x in ch if x["meta"]["bridge"] == 0), key=lambda x: hsh(x["id"])); Bn = sorted((x for x in ch if x["meta"]["bridge"] == 1), key=lambda x: hsh(x["id"])); n = min(len(A), len(Bn)); keep |= {x["meta"]["chain"] for x in A[:n] + Bn[:n]}
OUT = [x for x in OUT if "chain" not in x["meta"] or x["meta"]["chain"] in keep]
assert len({x["id"] for x in OUT}) == len(OUT)
EV = [x for x in OUT if x["meta"]["bank"] == "held"]; TR = [x for x in OUT if x["meta"]["bank"] == "train"]
json.dump(EV, open(HERE + "suite_cx.json", "w")); json.dump(TR, open(HERE + "suite_cx_train.json", "w"))
I = dict(cells=len(C), made=dict(info), held=dict(collections.Counter(x["task"] for x in EV)), train=dict(collections.Counter(x["task"] for x in TR)),
         held_by_set={f"{t}|set{s}": n for (t, s), n in sorted(collections.Counter((x["task"], x["meta"]["mod_set"]) for x in EV).items())}, held_gold={t: dict(collections.Counter(LET[x["gold"]] for x in EV if x["task"] == t and x["gold"] is not None)) for t in sorted({x["task"] for x in EV})},
         held_by_family={f"{t}|{f}": n for (t, f), n in sorted(collections.Counter((x["task"], x["meta"]["fam"]) for x in EV).items())}, held_entities=len({x["meta"]["start"] for x in EV}))
json.dump(I, open(HERE + "out/cx_info.json", "w"), indent=1); print(json.dumps(I, indent=1))
