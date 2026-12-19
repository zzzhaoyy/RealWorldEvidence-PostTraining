#!/usr/bin/env python3
"""Context PROFILES: the people asked about are defined by TWO baseline attributes at once (for example people who had diabetes and were taking a statin),
and the verified answer changes when ONE of the two attributes is switched (2026-12-18, second step after cx10_build.py).

Why: feedback 2026-12-18. The strength of the project is cohort-specific knowledge, so the question must carry the context of a concrete group of
people and its answer must be what UK Biobank shows for exactly that group.
Real data only, aggregates only. Reads discovery/out/profile/cells.json (subgroup/s12_profile_grid.py: every strong effect of an entity inside the four cells
of 42 attribute pairs, estimates of the two held-out regions through the gated judge). It runs no query.

A PROFILE is one cell of a 2 x 2 of two attributes. Two profiles are TWINS when they differ in exactly one attribute.
PAIR FORMS (the same question inside two twin profiles, kept only when the two verified answers differ; all rules are dv_spec.verdict, as in cx10_build.py)
    evid    does the cohort show the effect inside the profile, or bound it inside the margin (two letters)
    cmp     which of two targets has the stronger effect inside the profile, or no clear difference (three letters)
    pick3   which of three targets has the strongest effect inside the profile (three letters)
    size    disease course: rate ratio above 2, between 1.2 and 2, or not clearly raised inside the profile (three letters)
    mod     one effect, ONE attribute fixed ('consider only people who ...'): in which of the two groups of the OTHER attribute is the effect stronger, or
            no clear difference (three letters). The twin is the same question in the other part of the cohort. It asks whether an effect modification
            itself depends on the context.
An answer that ignores the switched attribute is right on at most one question of a pair (at most 50 on items, 0 on pairs).
The type of a question is form | effect family | switched attribute | other attribute. At most CAP pairs per entity, family, attribute pair and form (fixed hash order).
ENTITY SPLIT as everywhere: bank 'held' = validation and test entities, bank 'train' = training entities (for training on context questions later).
Output: multihop/suite_px.json, multihop/suite_px_train.json (format of drugbench/db_eval.py), multihop/out/px_info.json
Usage: python cx11_profile_build.py [cells file]"""
import collections, hashlib, itertools, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; sys.path.insert(0, D); import dv_spec as S
SRC = open(HERE + "cx10_build.py").read().split("\n")
def block(start, end):
    i = next(k for k, l in enumerate(SRC) if l.startswith(start)); j = next(k for k, l in enumerate(SRC) if k > i and l.startswith(end)); return "\n".join(SRC[i:j])
# the sentences of cx10_build.py, taken from its source so that both banks word an effect in the same way
exec(block("T2 = json.load", "def held("))                    # T2, GENE, LET, GROUP, SET1, COHORT, TAIL, hsh
exec(block("# ---------------------------------------------------------------- wording", "base = dict("))    # ent, tshow, USE, ONE, PICK, cap1, head, mc, order
exec(block("def allowed(", "def band("))                      # allowed, SIZE_OPT, EVID_OPT, LOG2
exec(block("SHOWN = ", "OBJ = []"))                           # SHOWN, SIZE_Q, EVID_Q
STABLE = os.environ.get("STABLE") == "1"       # STABLE=1 builds the complement: twin profiles with the SAME verified answer (a model that always changes its answer scores 0 on these pairs)
def skip(v0, v1): return v0 is None or v1 is None or ((v0 != v1) if STABLE else (v0 == v1))
PX = "ps" if STABLE else "px"
CAP = dict(evid=int(os.environ.get("CAP_EVID", 1)), cmp=int(os.environ.get("CAP_CMP", 1)), pick3=int(os.environ.get("CAP_PICK", 1)), size=int(os.environ.get("CAP_SIZE", 1)), mod=int(os.environ.get("CAP_MOD", 1)))
WHO = {"age": ("who were aged 60 or older at baseline", "who were younger than 60 at baseline"), "smoking": ("who smoked at baseline", "who did not smoke at baseline"),
       "obesity": ("who had obesity (BMI of 30 or more)", "who did not have obesity (BMI below 30)"), "diabetes": ("who had diabetes at baseline", "who did not have diabetes at baseline"),
       "statin": ("who were taking a statin at baseline", "who were not taking a statin at baseline"), "bpmed": ("who were taking blood-pressure medication at baseline", "who were not taking blood-pressure medication at baseline"),
       "ascvd": ("who had atherosclerotic cardiovascular disease at baseline", "who did not have atherosclerotic cardiovascular disease at baseline"),
       "ckd": ("who had chronic kidney disease at baseline", "who did not have chronic kidney disease at baseline"), "htn": ("who had hypertension on record", "who did not have hypertension on record"),
       "crp": ("who had hs-CRP of 2 mg/L or more", "who had hs-CRP below 2 mg/L"), "prs": ("who were in the top third of a coronary polygenic score", "who were in the lower two thirds of a coronary polygenic score"),
       "apoe4": ("who carried the APOE epsilon-4 allele (rs429358)", "who did not carry the APOE epsilon-4 allele")}
def profile(a, ia, b, ib):
    """the people of one cell in words: sex gives the noun, every other attribute a clause"""
    noun = "people"; cl = []
    for m, s in ((a, ia), (b, ib)):
        if m == "sex": noun = ("men", "women")[s]
        else: cl.append(WHO[m][s])
    return noun + " " + " and ".join(cl)
CF = sys.argv[1] if len(sys.argv) > 1 else D + "out/profile/cells.json"
C = {}; BY = collections.defaultdict(set)
for c in json.load(open(CF)):
    k = (c["pid"], c["fam"], c["target"], tuple(c["pair"]), tuple(c["cell"])); C[k] = c; BY[(c["pid"], c["fam"], tuple(c["pair"]))].add(c["target"])
def fold(c): return {"H1": tuple(c["h"][0]), "H2": tuple(c["h"][1])}
def E_(c): return c["claim"]["E"]
def versus(a, b):
    """two targets inside the same profile: 0 a stronger, 1 b stronger, 2 no clear difference, None undecided"""
    v = S.verdict(dict(form="contrast", A=E_(a), B=E_(b)), {f: [fold(a)[f], fold(b)[f]] for f in ("H1", "H2")})[0]; return v if v in (0, 1, 2) else None
def winner(cs):
    for i, c in enumerate(cs):
        if all(versus(c, m) == 0 for j, m in enumerate(cs) if j != i): return i
    return None
def shown(c):
    v = S.verdict(dict(form="effect", E=E_(c)), {f: [fold(c)[f]] for f in ("H1", "H2")})[0]; return True if v in (0, 1) else (False if v == 2 else None)
def band(c):
    f = fold(c); v, d, s = S.verdict(dict(form="effect", E=E_(c)), {x: [f[x]] for x in ("H1", "H2")})
    if v == 2: return 2
    if v == 0 and d - 1.96 * s > LOG2 and f["H1"][0] > LOG2 and f["H2"][0] > LOG2: return 0
    if v == 0 and d + 1.96 * s < LOG2: return 1
    return None
def modification(c0, c1):
    """the same effect in two disjoint groups: 0 stronger in the first, 1 in the second, 2 no clear difference, None undecided"""
    v = S.verdict(dict(form="contrast", A=E_(c0), B=E_(c1)), {f: [fold(c0)[f], fold(c1)[f]] for f in ("H1", "H2")})[0]; return v if v in (0, 1, 2) else None
base = dict(bench="Context profiles (UK Biobank)", scorer="acc", max_new=0, mode="letter")
OBJ = []      # dict(form, pid, fam, sw (switched attribute), ot (other attribute), os (its side), key, stems [for twin 0, twin 1], options, names, gold [twin 0, twin 1])
for (pid, fam, (a, b)), ts in sorted(BY.items()):
    ts = sorted(t for t in ts if allowed(pid, t))
    for sw, ot in ((a, b), (b, a)):
        def cell(t, s_sw, s_ot):            # the cell of target t with the switched attribute on side s_sw and the other attribute on side s_ot
            return C.get((pid, fam, t, (a, b), (s_sw, s_ot) if sw == a else (s_ot, s_sw)))
        def prof(s_sw, s_ot): return profile(a, s_sw, b, s_ot) if sw == a else profile(a, s_ot, b, s_sw)
        for os_ in (0, 1):
            tag = f"{pid}|{fam}|{sw}|{ot}{os_}"; G = [prof(0, os_), prof(1, os_)]; have = [t for t in ts if cell(t, 0, os_) and cell(t, 1, os_)]
            def add(form, key, stem, options, names, gold): OBJ.append(dict(form=form, pid=pid, fam=fam, sw=sw, ot=ot, os=os_, key=f"{tag}|{key}", stems=[stem.format(G=g) for g in G], options=options, names=names, gold=gold))
            n = 0
            for t in order("evid|" + tag, have):
                if n >= CAP["evid"]: break
                s0, s1 = shown(cell(t, 0, os_)), shown(cell(t, 1, os_))
                if skip(s0, s1): continue
                add("evid", t, EVID_Q(fam, pid, t), EVID_OPT, EVID_OPT, [0 if s0 else 1, 0 if s1 else 1]); n += 1
            n = 0
            for t in order("size|" + tag, have) if fam == "C2D" else []:
                if n >= CAP["size"]: break
                b0, b1 = band(cell(t, 0, os_)), band(cell(t, 1, os_))
                if skip(b0, b1): continue
                add("size", t, SIZE_Q(pid, t), SIZE_OPT, SIZE_OPT, [b0, b1]); n += 1
            cand = []
            for x, y in itertools.combinations(have, 2):
                v0, v1 = versus(cell(x, 0, os_), cell(y, 0, os_)), versus(cell(x, 1, os_), cell(y, 1, os_))
                if skip(v0, v1): continue
                cand.append((0 if 2 not in (v0, v1) else 1, hsh(f"cmp|{tag}|{x}|{y}"), x, y, v0, v1))
            for _, _, x, y, v0, v1 in sorted(cand)[:CAP["cmp"]]:
                o = order(f"{tag}|{x}|{y}", [x, y]); gi = lambda v: 2 if v == 2 else o.index((x, y)[v])
                add("cmp", f"{x}+{y}", PICK[fam](pid), [tshow(fam, t) for t in o] + ["no clear difference"], o + ["no clear difference"], [gi(v0), gi(v1)])
            n = 0
            for trio in sorted(itertools.combinations(have, 3), key=lambda tr: hsh(f"pick3|{tag}|{tr}")):
                if n >= CAP["pick3"]: break
                w0, w1 = winner([cell(t, 0, os_) for t in trio]), winner([cell(t, 1, os_) for t in trio])
                if skip(w0, w1): continue
                o = order(f"{tag}|{trio}", trio); add("pick3", "+".join(sorted(trio)), PICK[fam](pid), [tshow(fam, t) for t in o], o, [o.index(trio[w0]), o.index(trio[w1])]); n += 1
        # mod: the groups of `ot` are compared, inside each part of the cohort defined by `sw` (the twins differ in sw)
        n = 0
        for t in order(f"mod|{pid}|{fam}|{sw}|{ot}", ts):
            if n >= CAP["mod"]: break
            cs = [[cell(t, s_sw, s_ot) for s_ot in (0, 1)] for s_sw in (0, 1)]
            if any(c is None for r in cs for c in r): continue
            v0, v1 = modification(*cs[0]), modification(*cs[1])
            if skip(v0, v1): continue
            g1, g2 = GROUP[ot]; stem = f"the effect: {ONE[fam](pid, t)}. Consider only {{G}}. Inside this part of the cohort, in which of the two groups below is the effect stronger?"
            OBJ.append(dict(form="mod", pid=pid, fam=fam, sw=sw, ot=ot, os=None, key=f"{pid}|{fam}|{sw}|{ot}|{t}", stems=[stem.format(G=GROUP[sw][0]), stem.format(G=GROUP[sw][1])], options=[g1, g2, "no clear difference"], names=[g1, g2, "no clear difference"], gold=[v0, v1])); n += 1
OUT = []; info = collections.Counter()
for o in OBJ:
    x = T2[o["pid"]]; both1 = o["sw"] in SET1 and o["ot"] in SET1
    for g in (0, 1):
        m = dict(cohort="ukb", bank=("train" if x["split"] == "train" else "held"), split=x["split"], start=x["entity"], cluster=x["cluster"], kind=x["kind"], fam=o["fam"], mod=o["sw"], other=o["ot"], other_side=o["os"],
                 mod_set=(1 if both1 else 2), use=USE[o["fam"]], form=o["form"], type=f"{o['form']}|{o['fam']}|{o['sw']}|{o['ot']}", group=g, pair=f"{o['form']}|{o['key']}", names=o["names"], gold_name=o["names"][o["gold"][g]], twin_gold=o["names"][o["gold"][1 - g]])
        OUT.append(dict(base, id=f"{PX}|{o['form']}|{o['key']}|g{g}", task=f"{PX}/{o['form']}", labels=list(LET[:len(o["options"])]), user=mc(head(o["fam"], "One finding") + "\n\n" + cap1(o["stems"][g]), o["options"]), gold=o["gold"][g], meta=m))
    info[f"{o['form']} pairs"] += 1
assert len({x["id"] for x in OUT}) == len(OUT)
EV = [x for x in OUT if x["meta"]["bank"] == "held"]; TR = [x for x in OUT if x["meta"]["bank"] == "train"]
sfx = ("_stable" if STABLE else "") + os.environ.get("SUFFIX", "")
json.dump(EV, open(HERE + f"suite_px{sfx}.json", "w")); json.dump(TR, open(HERE + f"suite_px{sfx}_train.json", "w"))
cnt = lambda L, f: {str(k): n for k, n in sorted(collections.Counter(f(x) for x in L).items(), key=lambda kv: str(kv[0]))}
I = dict(cells=len(C), caps=CAP, pairs_made=dict(info), held=cnt(EV, lambda x: x["task"]), train=cnt(TR, lambda x: x["task"]), held_entities=len({x["meta"]["start"] for x in EV}), train_entities=len({x["meta"]["start"] for x in TR}),
         held_gold={t: cnt([x for x in EV if x["task"] == t], lambda x: LET[x["gold"]]) for t in sorted({x["task"] for x in EV})}, held_by_family=cnt(EV, lambda x: x["meta"]["fam"]), held_by_kind=cnt(EV, lambda x: x["meta"]["kind"]),
         held_by_switched=cnt(EV, lambda x: x["meta"]["mod"]), held_by_other=cnt(EV, lambda x: x["meta"]["other"]), held_by_set=cnt(EV, lambda x: f"{x['task']}|set{x['meta']['mod_set']}"))
json.dump(I, open(HERE + f"out/px_info{sfx}.json", "w"), indent=1); print(json.dumps(I, indent=1))
