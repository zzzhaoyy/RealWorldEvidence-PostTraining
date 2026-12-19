#!/usr/bin/env python3
"""RL trial v2, step 1 — the full grid of single effects per entity (same form inside a family, only the target differs), so that the FORM of a hypothesis carries no information.

Families (one entity, many targets):
  G2B  variant   -> each baseline biomarker        (per-allele difference, SD)
  G2D  variant   -> each condition                 (per-allele odds ratio)
  C2D  condition -> each later diagnosis            (rate ratio, people with a history of the condition vs without)
  C2B  condition -> each measurement                (standardised mean difference, with vs without the condition)
  B2C  condition <- each baseline biomarker         (hazard ratio of developing the condition, per SD)
  G2C  condition <- each variant                    (per-allele odds ratio of the condition)
  R2B  drug class -> each primary-care biomarker    (change after a first prescription minus matched non-starters, SD)
Every candidate is computed in region D through the gate (dv_env.evaluate: design rules + one gated tool call), then the judge fills its per-region caches for H1 and H2.
Usage: TB_FOLD=D python rl/r10_grid.py [workers=28]  ->  out/rl/grid.json"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import dv_env as E, dv_spec as S, dv_score as SC, dv_baseline as B
W = int(sys.argv[1]) if len(sys.argv) > 1 else 28; OUT = E.OUT + "rl/"
def cands(prob):
    k, x = prob["kind"], prob["entity"]
    if k == "gene":
        return [("G2B", b, dict(type="gen_bio", variant=x, biomarker=b)) for b in B.BASEB] + [("G2D", o, dict(type="gen_out", variant=x, outcome=o)) for o in B.OUTC]
    if k == "drug": return [("R2B", b, dict(type="drug_bio", drug_class=x, biomarker=b)) for b in B.PCB]
    hi, lo = f"h_{x}==1", f"h_{x}==0"
    return ([("C2D", o, dict(type="rate", high=hi, low=lo, outcome=o)) for o in B.OUTC if o != x] + [("C2B", v, dict(type="mean", var=v, high=hi, low=lo)) for v in B.BASEB + B.TRAJ] +
            [("B2C", m, dict(type="hr", exposure=m, outcome=x)) for m in B.BASEB] + [("G2C", v, dict(type="gen_out", variant=v, outcome=x)) for v in E.VARIANTS])
def one(pid):
    prob = E.PROB[pid]; out = []; void = {}
    for fam, tgt, e in cands(prob):
        r = E.evaluate(dict(form="effect", E=e, p={"none": 1.0}), prob, set())
        if r["status"] != "ok": k = (r.get("reason") or "")[:2]; void[k] = void.get(k, 0) + 1; continue
        out.append(dict(fam=fam, target=tgt, claim=r["claim"], family=r["family"], d=r["d"], se=r["se"]))
    return pid, out, void
if __name__ == "__main__":
    t0 = time.time(); E.tb.person(); E.tb.dx(); E.tb.rxidx()
    import multiprocessing as mp
    with mp.get_context("fork").Pool(W) as pool: res = pool.map(one, list(E.PROB), chunksize=1)
    G = {pid: out for pid, out, _ in res}; void = {}
    for _, _, v in res:
        for k, n in v.items(): void[k] = void.get(k, 0) + n
    E.save(G, OUT + "grid.json"); n = sum(len(v) for v in G.values()); print("grid: problems", len(G), "candidates", n, "| not usable, by rule:", void, "|", round(time.time() - t0), "s", flush=True)
    import collections; print("by family:", dict(collections.Counter(c["fam"] for v in G.values() for c in v)), flush=True)
    ALL = {c["family"]: c["claim"] for v in G.values() for c in v}; SC.judge(ALL, "rl_grid", workers=W); print("judge caches filled", round(time.time() - t0), "s", flush=True)
    meta = {pid: dict(kind=E.PROB[pid]["kind"], entity=E.PROB[pid]["entity"], cluster=E.CLUSTER[pid], split=next(s for s in ("train", "val", "test", "test2") if pid in E.PIDS[s])) for pid in G}
    E.save(meta, OUT + "grid_meta.json")
