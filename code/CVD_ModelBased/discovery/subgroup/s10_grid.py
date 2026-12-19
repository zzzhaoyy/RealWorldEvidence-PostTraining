#!/usr/bin/env python3
"""Deeper questions, step 1 — effect modification: for every clear effect of an entity on a target, the SAME effect inside two disjoint groups of people (men / women, 60+ / under 60, current smokers / others, obesity / none, diabetes / none).
Example: per-allele odds ratio of dementia for the APOE variant rs429358, among current smokers versus among people who do not currently smoke.

Only pairs (entity, target) whose overall effect is clear in region D are taken (|z| >= 4.5 and at least the margin), because a difference between groups can only be judged when there is an effect to modify.
Each pair and modifier is one formal claim (contrast in the population; dv_spec rules O2-O4 are checked by code: disjoint groups, no group defined by the outcome). Region D is computed here through the gate; the judge then fills H1 and H2.
2026-12-04 SUB_SET=v2 (request: more questions like these): eight further clinical modifiers, written to out/subgroup_v2/ (the five original ones are untouched):
statin / blood-pressure medication at baseline, prior atherosclerotic CVD (secondary vs primary prevention), CKD, hypertension on record, hs-CRP >= 2 mg/L,
top-third coronary polygenic score, APOE e4 carriage. Contrasts whose modifier is the entity itself (an APOE variant with the APOE modifier, a statin or
blood-pressure drug class with its own medication flag) are skipped.
Usage: [SUB_SET=v2] TB_FOLD=D python subgroup/s10_grid.py [workers=24]  ->  out/subgroup[_v2]/grid.json"""
import sys, os, json, time, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import dv_env as E, dv_spec as S, dv_score as SC
W = int(sys.argv[1]) if len(sys.argv) > 1 else 24
V2 = os.environ.get("SUB_SET") == "v2"
MODS = {"sex": ("male==1", "male==0"), "age": ("age>=60", "age<60"), "smoking": ("cur==1", "cur==0"), "obesity": ("bmi>=30", "bmi<30"), "diabetes": ("dm==1", "dm==0")}
if V2: MODS = {"statin": ("statin==1", "statin==0"), "bpmed": ("bpmed==1", "bpmed==0"), "ascvd": ("ascvd==1", "ascvd==0"), "ckd": ("ckd==1", "ckd==0"), "htn": ("c_htn==1", "c_htn==0"),
               "crp": ("crp>=2", "crp<2"), "prs": ("prs_top==1", "prs_top==0"), "apoe4": ("g_rs429358>=1", "g_rs429358==0")}
SELF = {"apoe4": {"G_rs429358", "G_rs7412"}, "statin": {"R_statin"}, "bpmed": {"R_raas", "R_ccb", "R_thiazide", "R_bblocker", "R_loop", "R_bp"}}   # modifier = the entity itself
OUT = E.OUT + ("subgroup_v2/" if V2 else "subgroup/"); os.makedirs(OUT, exist_ok=True); os.chmod(OUT, 0o700)
ZD = 4.5; CAP = {"C2D": 24}
G = json.load(open(E.OUT + "rl/grid.json"))
def pick(pid):
    by = collections.defaultdict(list)
    for c in G[pid]:
        e = c["claim"]["E"]; m = S.MARGIN[S.EST[e["type"]]["scale"]]
        if abs(c["d"]) >= m and abs(c["d"]) / c["se"] >= ZD: by[c["fam"]].append(c)
    return [c for fam, cs in by.items() for c in sorted(cs, key=lambda c: -abs(c["d"]) / c["se"])[:CAP.get(fam, 10 ** 6)]]
def one(pid):
    prob = E.PROB[pid]; out = []; void = collections.Counter()
    for c in pick(pid):
        e = c["claim"]["E"]
        for mod, (wa, wb) in MODS.items():
            if pid in SELF.get(mod, ()): void["self"] += 1; continue
            r = E.evaluate(dict(form="contrast", A=dict(e, where=wa), B=dict(e, where=wb), p={"none": 1.0}), prob, set())
            if r["status"] != "ok": void[(r.get("reason") or "")[:2]] += 1; continue
            out.append(dict(fam=c["fam"], target=c["target"], mod=mod, claim=r["claim"], family=r["family"], est=r["est"], d=r["d"], se=r["se"], main=[c["d"], c["se"]]))
    return pid, out, dict(void)
if __name__ == "__main__":
    t0 = time.time(); E.tb.person(); E.tb.dx(); E.tb.rxidx(); pids = [p for p in G if pick(p)]; print("entities with at least one clear effect:", len(pids), "| pairs", sum(len(pick(p)) for p in pids), flush=True)
    import multiprocessing as mp
    res = []
    with mp.get_context("fork").Pool(W) as pool:
        for i, r in enumerate(pool.imap_unordered(one, sorted(pids, key=lambda p: -len(pick(p))), chunksize=1)):
            res.append(r)
            if (i + 1) % 20 == 0: print(f"   D {i + 1}/{len(pids)} entities {time.time() - t0:.0f}s", flush=True)
    SG = {pid: out for pid, out, _ in res}; void = collections.Counter()
    for _, _, v in res: void.update(v)
    E.save(SG, OUT + "grid.json"); n = sum(len(v) for v in SG.values()); print("subgroup grid: entities", len(SG), "contrasts", n, "| not usable, by rule:", dict(void), "|", round(time.time() - t0), "s", flush=True)
    print("by family:", dict(collections.Counter(c["fam"] for v in SG.values() for c in v)), "| by modifier:", dict(collections.Counter(c["mod"] for v in SG.values() for c in v)), flush=True)
    ALL = {c["family"]: c["claim"] for v in SG.values() for c in v}; V = SC.judge(ALL, "sub_grid_v2" if V2 else "sub_grid", workers=W); print("judge done", round(time.time() - t0), "s | labels", dict(collections.Counter(str(x) for x in V.values())), flush=True)
    print("s10 done", flush=True)
