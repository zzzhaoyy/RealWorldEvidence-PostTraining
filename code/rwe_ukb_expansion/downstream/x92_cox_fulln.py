#!/usr/bin/env python3
"""Hazard-ratio answers without the 120,000-person cap (audit D4, 2026-12-12).
toolbox2.cox samples at most max_n = 120,000 people of a region (random_state 0) BEFORE excluding prevalent cases and missing values; the judge never passed
max_n, so every B2C estimate of the held-out regions H1 (138,257 people) and H2 (194,402) was computed on a 120,000-person sample. This script recomputes the
hazard-ratio estimates behind the UK Biobank TEST questions of family B2C on all people of each region and repeats the verdict rule.
  TB_FOLD=H1 python x92_cox_fulln.py exec [workers]    estimates -> CVD_ModelBased/discovery/out/judge_fulln/H1/ (mode 700; one file per estimate, estimate and SE only)
  TB_FOLD=H2 python x92_cox_fulln.py exec [workers]
  python x92_cox_fulln.py report                        label migration and model scores -> out/cox_fulln.json (aggregates; no data access)
The tool call is the gated one of the judge (toolbox2.call) with max_n raised; nothing else changes.
STATUS 2026-12-12: NOT RUN. The disclosure gate refuses the call ("these parameters are fixed by the toolbox: max_n"; disclosure.py lists max_n among the
parameters no caller may set, because caller-chosen sub-samples could single people out). The gate is not bypassed here. Running this needs the cap changed inside
the toolbox itself, which is the data owner's decision. Verified on one estimate (H1, sbp -> angina): the gated call with the default cap reproduces the cached
judge estimate exactly, so the cached B2C answers were computed with the cap."""
import json, os, sys, math, hashlib, time, collections
H = os.path.dirname(os.path.abspath(__file__)) + "/"; ROOT = "/path/to/workspace/CVD_ModelBased/discovery/"; sys.path.insert(0, ROOT); sys.path.insert(0, os.path.normpath(ROOT + "../toolbox"))
import dv_spec as S
OUT = ROOT + "out/rl/"; JOLD = ROOT + "out/judge/"; JNEW = ROOT + "out/judge_fulln/"
def cf(d, fold, e): return d + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
G = json.load(open(OUT + "grid.json")); CL = {(pid, c["fam"], c["target"]): c["claim"]["E"] for pid in G for c in G[pid]}
def pairs():
    out = []
    for form, fn in (("within", "judge_questions.json"), ("cross", "judge_questions_x.json")):
        for q in json.load(open(OUT + fn)):
            if q["split"] != "test" or q["fam"] != "B2C": continue
            ea, eb = (CL[(q["pid"], "B2C", q["a"])], CL[(q["pid"], "B2C", q["b"])]) if form == "within" else (CL[(q["pid"], "B2C", q["target"])], CL[(q["pid_b"], "B2C", q["target"])])
            out.append((form, q, ea, eb))
    return out
def _one(e):
    import toolbox2 as tb
    name, args = S.call_of(e); assert name == "cox"
    try: r = tb.call(name, dict(args, max_n=10 ** 9)); x = S.extract(e, r); err = None if x else str((r or {}).get("error") or "no estimate")[:200]
    except Exception as ex: x, err = None, "tool failed: " + type(ex).__name__ + " " + str(ex)[:120]
    f = cf(JNEW, os.environ["TB_FOLD"], e); tmp = f + f".{os.getpid()}.tmp"; json.dump(dict(e=e, x=x, err=err, max_n="none"), open(tmp, "w")); os.chmod(tmp, 0o600); os.replace(tmp, f); return x is not None
if sys.argv[1] == "exec":
    fold = os.environ.get("TB_FOLD"); assert fold in ("H1", "H2"); os.makedirs(JNEW + fold, exist_ok=True); os.chmod(JNEW, 0o700); os.chmod(JNEW + fold, 0o700)
    todo = {}
    for _, _, ea, eb in pairs():
        for e in (ea, eb):
            assert e["type"] == "hr", e
            if not os.path.exists(cf(JNEW, fold, e)): todo[S.ekey(e)] = e
    print(fold, "estimates to compute", len(todo), flush=True)
    if todo:
        import toolbox2 as tb, toolbox as _t
        assert _t.FOLD == fold; tb.person(); tb.dx(); t0 = time.time()
        import multiprocessing as mp
        with mp.get_context("fork").Pool(min(int(sys.argv[2]) if len(sys.argv) > 2 else 6, len(todo))) as pool: ok = pool.map(_one, list(todo.values()), chunksize=1)
        print(fold, "done", len(ok), "estimable", sum(ok), round(time.time() - t0), "s", flush=True)
else:
    import numpy as np
    def held(d, fold, e):
        f = cf(d, fold, e)
        if not os.path.exists(f): return None
        x = json.load(open(f))["x"]; return tuple(x) if x else None
    C = collections.Counter(); FL = {}; ratio = []
    for form, q, ea, eb in pairs():
        old = {f: [held(JOLD, f, ea), held(JOLD, f, eb)] for f in ("H1", "H2")}; new = {f: [held(JNEW, f, ea), held(JNEW, f, eb)] for f in ("H1", "H2")}
        claim = dict(form="contrast", A=ea, B=eb); v0 = S.verdict(claim, old)[0]; assert v0 == q["gold"], q["qid"]
        if any(x is None for f in new for x in new[f]): C[(form, "not estimable on all people")] += 1; continue
        v1 = S.verdict(claim, new)[0]; C[(form, f"{v0}->{v1}")] += 1; FL[f"ukb|test|{form}|{q['qid']}"] = v1
        ratio += [new[f][k][1] / old[f][k][1] for f in ("H1", "H2") for k in (0, 1)]
    J = dict(migration={f"{a}|{b}": n for (a, b), n in sorted(C.items())}, se_ratio_fulln_over_capped=dict(median=round(float(np.median(ratio)), 3), p10=round(float(np.percentile(ratio, 10)), 3), p90=round(float(np.percentile(ratio, 90)), 3)), scores={})
    n = sum(C.values()); same = sum(v for (f, k), v in C.items() if "->" in k and k.split("->")[0] == k.split("->")[1]); J["n_questions"] = n; J["same_verdict"] = same; J["same_verdict_pct"] = round(100 * same / max(1, n), 1)
    SU = {x["id"]: x for x in json.load(open(H + "suite.json")) if x["id"] in FL}
    for s, rs in dict(base=["base"], sft=["sft_s0", "sft_s1"]).items():
        R = [json.load(open(H + f"out/{r}.json")) for r in rs]; SC = [dict(zip(d["ids"], d["s0"])) for d in R]
        for name, gold in (("stored answers", {i: SU[i]["gold"] for i in SU}), ("answers on all people", FL)):
            D = [i for i in SU if gold[i] in (0, 1)]; J["scores"][f"{s}|{name}"] = dict(n_dir=len(D), forced_choice=round(100 * float(np.mean([[int(np.argmax(sc[i][:2])) == gold[i] for i in D] for sc in SC])), 2))
    json.dump(J, open(H + "out/cox_fulln.json", "w"), indent=1); print(json.dumps(J, indent=1))
