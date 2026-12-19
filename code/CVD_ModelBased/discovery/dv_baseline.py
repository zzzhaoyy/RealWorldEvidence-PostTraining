#!/usr/bin/env python3
"""Replication-verified discovery — baselines without a language model.

For every problem, hypotheses are drawn at random from a template space built from the catalogue (the same claim language and design rules as for the executor), computed in region D, and turned into claims:
  random     the first KMAX valid, estimable claims; probabilities from the plug-in rule (dv_spec.plug_in: the predictive distribution of the held-out difference given region D)
  scan_top   draw NSCAN valid claims, keep the KMAX with the largest |z| in region D ("report what looks most significant"); same plug-in probabilities, with no allowance for the selection
Usage: python dv_baseline.py [seed=0] [workers=16]  ->  out/baseline/pool_s<seed>.json (every drawn claim with its region-D result), rows_random_s<seed>.json, rows_scan_top_s<seed>.json"""
import os, sys, json, random, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dv_env as E, dv_spec as S
NSCAN = 30; MAXTRY = 240
Z = [("male==1", "male==0"), ("age>=60", "age<60"), ("dm==1", "dm==0"), ("bmi>=30", "bmi<30"), ("cur==1", "cur==0"), ("statin==1", "statin==0"), ("g_rs429358>=1", "g_rs429358==0")]
OUTC = sorted(E.ENT["conditions"]) + ["mace", "death", "hf", "af"]; BASEB = ["ldl", "hdl", "tg", "apob", "lpa", "crp", "hba1c", "egfr", "bmi", "sbp"]; PCB = ["weight", "sbp", "hba1c", "ldl", "hdl", "tg", "egfr", "glucose"]
TRAJ = [f + "_pslope6" for f in ("hba1c", "ldl", "hdl", "tg", "egfr", "sbp", "weight")]; CLASSES = sorted(c for c, n in E.ENT["drugs"].items() if (n or 0) >= 500)
def draw(prob, rnd):
    """one random hypothesis about the problem's entity (no probabilities)."""
    k, x = prob["kind"], prob["entity"]; o, o2 = rnd.sample(OUTC, 2); b, b2 = rnd.sample(BASEB, 2); za, zb = rnd.choice(Z); pop = lambda e: (dict(e, where=za), dict(e, where=zb))
    if k == "gene":
        t = rnd.randrange(6)
        if t == 0: return dict(form="effect", E=dict(type="gen_out", variant=x, outcome=o))
        if t == 1: return dict(form="effect", E=dict(type="gen_bio", variant=x, biomarker=b))
        if t == 2: A, B = pop(dict(type="gen_out", variant=x, outcome=o)); return dict(form="contrast", A=A, B=B)
        if t == 3: A, B = pop(dict(type="gen_bio", variant=x, biomarker=b)); return dict(form="contrast", A=A, B=B)
        if t == 4: return dict(form="contrast", A=dict(type="gen_out", variant=x, outcome=o), B=dict(type="gen_out", variant=x, outcome=o2))
        return dict(form="contrast", A=dict(type="gen_bio", variant=x, biomarker=b), B=dict(type="gen_bio", variant=x, biomarker=b2))
    if k == "drug":
        t = rnd.randrange(5); pb, pb2 = rnd.sample(PCB, 2); c2 = rnd.choice([c for c in CLASSES if c != x])
        if t == 0: return dict(form="effect", E=dict(type="drug_bio", drug_class=x, biomarker=pb))
        if t == 1: A, B = pop(dict(type="drug_bio", drug_class=x, biomarker=pb)); return dict(form="contrast", A=A, B=B)
        if t == 2: return dict(form="contrast", A=dict(type="drug_bio", drug_class=x, biomarker=pb), B=dict(type="drug_bio", drug_class=c2, biomarker=pb))
        if t == 3: return dict(form="contrast", A=dict(type="drug_bio", drug_class=x, biomarker=pb), B=dict(type="drug_bio", drug_class=x, biomarker=pb2))
        return dict(form="effect", E=dict(type="drug_out", class_a=x, class_b=c2, outcome=o))
    t = rnd.randrange(9); hi, lo = f"h_{x}==1", f"h_{x}==0"; m, m2 = rnd.sample(BASEB, 2); v = rnd.choice(E.VARIANTS)
    if t == 0: return dict(form="effect", E=dict(type="rate", high=hi, low=lo, outcome=o))
    if t == 1: A, B = pop(dict(type="rate", high=hi, low=lo, outcome=o)); return dict(form="contrast", A=A, B=B)
    if t == 2: return dict(form="contrast", A=dict(type="rate", high=hi, low=lo, outcome=o), B=dict(type="rate", high=hi, low=lo, outcome=o2))
    if t == 3: return dict(form="effect", E=dict(type="mean", var=rnd.choice(BASEB + TRAJ), high=hi, low=lo))
    if t == 4: return dict(form="effect", E=dict(type="hr", exposure=m, outcome=x))
    if t == 5: A, B = pop(dict(type="hr", exposure=m, outcome=x)); return dict(form="contrast", A=A, B=B)
    if t == 6: return dict(form="contrast", A=dict(type="hr", exposure=m, outcome=x), B=dict(type="hr", exposure=m2, outcome=x))
    if t == 7: return dict(form="effect", E=dict(type="gen_out", variant=v, outcome=x))
    A, B = pop(dict(type="gen_out", variant=v, outcome=x)); return dict(form="contrast", A=A, B=B)
def pool_one(args):
    pid, seed = args; prob = E.PROB[pid]; rnd = random.Random(f"{seed}|{pid}"); seen = set(); ok = []; tried = 0; void = {}
    while len(ok) < NSCAN and tried < MAXTRY:
        tried += 1; raw = draw(prob, rnd); raw["p"] = dict(none=1.0)          # 'none' never contradicts region D; the probabilities are set below
        r = E.evaluate(raw, prob, seen)
        if r["status"] != "ok": k = (r.get("reason") or "")[:2]; void[k] = void.get(k, 0) + 1; continue
        r["p"] = S.plug_in(r["d"], r["se"], S.scale_of(r["claim"])); ok.append(r)
    return dict(pid=pid, tried=tried, void=void, claims=ok)
def as_rows(pool, pick):
    rows = []
    for x in pool:
        cl = pick(x["claims"]); rows.append(dict(pid=x["pid"], rep=0, answered=True, claims=cl, n_claims=len(cl), n_ok=len(cl), rounds=0, calls=0, base_calls=0, tok_in=0, tok_out=0, tokens=0, errors=[], log=[]))
    return rows
if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; workers = int(sys.argv[2]) if len(sys.argv) > 2 else 16; D = E.OUT + "baseline/"; os.makedirs(D, exist_ok=True); os.chmod(D, 0o700); t0 = time.time()
    E.tb.person(); E.tb.dx(); E.tb.rxidx()
    import multiprocessing as mp
    with mp.get_context("fork").Pool(workers) as pool: P = pool.map(pool_one, [(p, seed) for p in E.PROB], chunksize=1)
    E.save(P, D + f"pool_s{seed}.json"); print("pool", sum(len(x["claims"]) for x in P), "valid claims;", sum(x["tried"] for x in P), "drawn;", round(time.time() - t0), "s", flush=True)
    E.save(as_rows(P, lambda c: c[:E.KMAX]), D + f"rows_random_s{seed}.json")
    E.save(as_rows(P, lambda c: sorted(c, key=lambda r: -abs(r["d"] / r["se"]))[:E.KMAX]), D + f"rows_scan_top_s{seed}.json")
    void = {}
    for x in P:
        for k, v in x["void"].items(): void[k] = void.get(k, 0) + v
    print("drawn claims refused, by rule:", void)
