#!/usr/bin/env python3
"""Replication-verified discovery — the judge. It re-computes claims in the two HELD-OUT regions and gives back a verdict LABEL per claim, never a number.

  TB_FOLD=H1 python dv_judge.py exec <request.json> [workers]     estimates of every claim in one held-out region -> out/judge/<fold>/ (private cache, one file per estimate)
  TB_FOLD=H2 python dv_judge.py exec <request.json> [workers]
  python dv_judge.py verdict <request.json> <verdicts.json>      combines the two regions with the fixed rule (dv_spec.verdict): {family: label}; no data access

request.json = list of {"family": ..., "claim": <normalised claim without probabilities>}.
Labels: 0 ('up' / 'A'), 1 ('down' / 'B'), 2 ('none'), "amb" (neither clearly different nor clearly the same), "weak" (the effect being compared is itself unclear), "na" (not estimable in a held-out region).
Every estimate goes through the same gated tool call as in region D (same code, same disclosure rules, a ledger per region). The agent-side process (dv_env.py) asserts TB_FOLD == "D" and never opens out/judge/;
a second file <verdicts.json>.detail.json keeps the pooled held-out difference for the experimenter's reporting only."""
import os, sys, json, hashlib, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dv_spec as S
JDIR = HERE + "/out/judge/"
def cfile(fold, e): return JDIR + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
def _one(e):
    import toolbox2 as tb
    try: r = tb.call(*S.call_of(e)); x = S.extract(e, r); err = None if x else str((r or {}).get("error") or "no estimate")[:200]
    except Exception as ex: x, err = None, "tool failed: " + type(ex).__name__
    f = cfile(os.environ["TB_FOLD"], e); tmp = f + f".{os.getpid()}.tmp"; json.dump(dict(e=e, x=x, err=err), open(tmp, "w")); os.chmod(tmp, 0o600); os.replace(tmp, f); return x is not None
def main_exec(req, workers):
    fold = os.environ.get("TB_FOLD"); assert fold in ("H1", "H2"), "exec needs TB_FOLD=H1 or H2"
    os.makedirs(JDIR + fold, exist_ok=True); os.chmod(JDIR, 0o700); os.chmod(JDIR + fold, 0o700)
    todo = {}
    for q in json.load(open(req)):
        for e in S.ests(q["claim"]):
            if not os.path.exists(cfile(fold, e)): todo[S.ekey(e)] = e
    t0 = time.time(); print(fold, "estimates to compute", len(todo), flush=True)
    if not todo: return
    sys.path.insert(0, os.path.normpath(HERE + "/../toolbox")); import toolbox2 as tb, toolbox as _t
    assert _t.FOLD == fold
    tb.person(); tb.dx(); tb.rxidx()          # loaded once, shared by the forked workers
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(workers, len(todo))) as pool: ok = pool.map(_one, list(todo.values()), chunksize=1)
    print(fold, "done", len(ok), "estimable", sum(ok), round(time.time() - t0), "s", flush=True)
def main_verdict(req, out):
    V = {}; DET = {}
    for q in json.load(open(req)):
        c = q["claim"]; pf = {}
        for fold in ("H1", "H2"):
            xs = []
            for e in S.ests(c):
                f = cfile(fold, e); xs.append(tuple(json.load(open(f))["x"]) if os.path.exists(f) and json.load(open(f))["x"] else None)
            pf[fold] = xs
        if any(x is None for xs in pf.values() for x in xs): V[q["family"]] = "na"; DET[q["family"]] = dict(v="na"); continue
        v, d, s = S.verdict(c, pf); V[q["family"]] = v; DET[q["family"]] = dict(v=v, d=d, se=s, folds=pf)
    json.dump(V, open(out, "w")); os.chmod(out, 0o600); json.dump(DET, open(out + ".detail.json", "w")); os.chmod(out + ".detail.json", 0o600)
    print("verdicts", len(V), {str(k): list(V.values()).count(k) for k in (0, 1, 2, "amb", "weak", "na")})
if __name__ == "__main__":
    if sys.argv[1] == "exec": main_exec(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 12)
    else: main_verdict(sys.argv[2], sys.argv[3])
