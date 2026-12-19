#!/usr/bin/env python3
"""Context profiles, step 1: the SAME clear effect of an entity inside groups of people defined by TWO baseline attributes at once
(for example people with diabetes who take a statin, against people with diabetes who do not).
Written 2026-12-18 after feedback that the questions carried too little cohort context.

Effects: the strongest effects per entity and family (overall |z| in region D, taken from the single-attribute grids of s10_grid.py), at most CAPK each.
Attributes: the 13 grouping variables of s10_grid.py, each with a rule-defined role.
   demographic  sex, age
   treatment    statin, bpmed            (medication flags; they only define the population)
   state        smoking, obesity, diabetes, ascvd, ckd, htn, crp, prs, apoe4
Profiles: every pair of attributes except two 'state' attributes (42 pairs, four cells each). STATES=a,b,c keeps only those state attributes.
Pairs in which an attribute is the entity itself are skipped (the SELF rule of s10_grid.py).
Every cell is ONE formal claim of the form 'effect' whose population is a conjunction written in "where". It passes the same design rules (dv_spec.check_static,
dv_spec.relevant) and the same gated tool call as every other claim. No disclosure rule is changed or bypassed: a cell the gate refuses has no estimate and is dropped.
Only the two held-out regions are computed (the judge, dv_judge.py exec), because questions take their answers from H1 and H2 only.
Usage: python subgroup/s12_profile_grid.py [workers per region = 13]   ->  out/profile/cells.json (mode 600): the claims, with the held-out estimates
       PILOT=30 ... takes 30 (entity, effect) units spread over the list and writes out/profile/pilot.json."""
import sys, os, json, time, collections, itertools, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import dv_env as E, dv_spec as S, dv_score as SC
W = int(sys.argv[1]) if len(sys.argv) > 1 else 13
MODS = {"sex": ("male==1", "male==0"), "age": ("age>=60", "age<60"), "smoking": ("cur==1", "cur==0"), "obesity": ("bmi>=30", "bmi<30"), "diabetes": ("dm==1", "dm==0"),
        "statin": ("statin==1", "statin==0"), "bpmed": ("bpmed==1", "bpmed==0"), "ascvd": ("ascvd==1", "ascvd==0"), "ckd": ("ckd==1", "ckd==0"), "htn": ("c_htn==1", "c_htn==0"),
        "crp": ("crp>=2", "crp<2"), "prs": ("prs_top==1", "prs_top==0"), "apoe4": ("g_rs429358>=1", "g_rs429358==0")}
ROLE = {m: "state" for m in MODS}; ROLE.update(sex="demographic", age="demographic", statin="treatment", bpmed="treatment")
KEEP = set(os.environ["STATES"].split(",")) if os.environ.get("STATES") else None
PAIRS = [(a, b) for a, b in itertools.combinations(MODS, 2) if not (ROLE[a] == "state" and ROLE[b] == "state") and all(KEEP is None or ROLE[m] != "state" or m in KEEP for m in (a, b))]
SELF = {"apoe4": {"G_rs429358", "G_rs7412"}, "statin": {"R_statin"}, "bpmed": {"R_raas", "R_ccb", "R_thiazide", "R_bblocker", "R_loop", "R_bp"}}
CAPK = int(os.environ.get("CAPK", 4)); PILOT = int(os.environ.get("PILOT", 0))
OUT = E.OUT + "profile/"; os.makedirs(OUT, exist_ok=True); os.chmod(OUT, 0o700); J = E.OUT + "judge/"
def effects():
    """[(pid, family, target), estimate without a population]: the CAPK strongest effects per entity and family"""
    eff = {}
    for d in ("subgroup/grid.json", "subgroup_v2/grid.json"):
        for pid, cells in json.load(open(E.OUT + d)).items():
            for c in cells:
                e = dict(c["claim"]["A"]); e.pop("where", None); eff[(pid, c["fam"], c["target"])] = (e, abs(c["main"][0]) / c["main"][1])
    by = collections.defaultdict(list)
    for k, (e, z) in eff.items(): by[(k[0], k[1])].append((z, k, e))
    return [(k, e) for g in sorted(by) for z, k, e in sorted(by[g], key=lambda t: (-t[0], t[1]))[:CAPK]]
def held(fold, e):
    f = J + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
    if not os.path.exists(f): return None
    x = json.load(open(f))["x"]; return list(x) if x else None
if __name__ == "__main__":
    t0 = time.time(); T = effects()
    if PILOT: T = T[::max(1, len(T) // PILOT)][:PILOT]
    cells = []; void = collections.Counter()
    for (pid, fam, target), e in T:
        prob = E.PROB[pid]
        for a, b in PAIRS:
            if pid in SELF.get(a, ()) or pid in SELF.get(b, ()): void["self"] += 4; continue
            for ia in (0, 1):
                for ib in (0, 1):
                    try: c = S.norm_claim(dict(form="effect", E=dict(e, where=f"({MODS[a][ia]}) & ({MODS[b][ib]})"), p={"none": 1.0}))
                    except S.SpecError as ex: void[str(ex)[:2]] += 1; continue
                    bad = S.check_static(c, E.CAT)
                    if bad: void[bad[:2]] += 1; continue
                    if not S.relevant(c, prob): void["O7"] += 1; continue
                    c = {k: v for k, v in c.items() if k != "p"}; cells.append(dict(pid=pid, fam=fam, target=target, pair=[a, b], cell=[ia, ib], claim=c, family=S.family(c)))
    print("attribute pairs", len(PAIRS), "| (entity, effect) units", len(T), "| cells", len(cells), "| refused by a design rule:", dict(void), "| workers per region", W, flush=True)
    tag = "profile_pilot" if PILOT else "profile_grid"
    V = SC.judge({c["family"]: c["claim"] for c in cells}, tag, workers=W)
    print("judge done", round(time.time() - t0), "s | labels", dict(collections.Counter(str(x) for x in V.values())), flush=True)
    out = []
    for c in cells:
        h = [held(f, c["claim"]["E"]) for f in ("H1", "H2")]
        if any(x is None for x in h): continue
        out.append(dict(c, h=h, v=V.get(c["family"])))
    E.save(out, OUT + ("pilot.json" if PILOT else "cells.json"))
    print("cells with an estimate in both held-out regions:", len(out), "of", len(cells), "| by pair:", dict(collections.Counter("x".join(c["pair"]) for c in out)), flush=True)
    print("clear inside the cell (label 0 or 1), by pair:", dict(collections.Counter("x".join(c["pair"]) for c in out if c["v"] in (0, 1))), flush=True)
    print("s12 done", round(time.time() - t0), "s", flush=True)
