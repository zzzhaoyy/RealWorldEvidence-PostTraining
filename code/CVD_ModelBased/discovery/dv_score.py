#!/usr/bin/env python3
"""Replication-verified discovery — verdicts, the closed-book prior, the reward and the comparison of two harnesses.

reward of one claim (only when it kept every design rule AND the held-out regions reach a conclusion v):
    r = Brier(prior, v) - Brier(p, v),   Brier(q, v) = sum_k (q_k - 1[k = v])^2
  p = the executor's probabilities after querying region D; prior = the probabilities of a frozen model that reads the same formal claim and no data.
  r > 0: the data moved the executor towards what the held-out regions establish, beyond what the prior expected. Copying the prior gives 0; a textbook claim gives about 0; a confident claim that fails loses.
  Void claims (a design rule broken) and claims the held-out regions cannot decide earn 0.
reward of a problem = sum over its claims (at most KMAX).
Two other objectives are computed for the ablation lines: r_np (no prior term: 2/3 - Brier(p, v), i.e. skill over a uniform guess) and donly (no judge at all: the number of directional claims that region D itself supports)."""
import os, sys, json, subprocess, time, threading, re
import numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dv_env as E, dv_spec as S
PY = sys.executable; _lock = threading.Lock()
for d in ("judge_req", "prior"): os.makedirs(E.OUT + d, exist_ok=True); os.chmod(E.OUT + d, 0o700)
# A contrast can be written "A versus B" or "B versus A": the hypothesis (and its family key) is the same, but the labels 0 = A, 1 = B are not.
# Verdicts and priors are therefore always computed for ONE fixed order of the two estimates (`canon`) and turned back to the order of the claim at hand (`orient`).
# (Fixed 2026-11-25. Before, the label of whichever order came last in a call was used for both: at most 2 of 344 claims in any evaluation of the loops, 4 of 5,040 in the baseline pool.)
def canon(c):
    """-> (the claim with A and B in the fixed order, True if that swapped them)"""
    if c["form"] == "contrast" and S.ekey(c["A"]) > S.ekey(c["B"]): return dict(c, A=c["B"], B=c["A"]), True
    return c, False
def orient(x, flipped):
    """a verdict label or a probability list for the fixed order -> for the order of the claim"""
    if not flipped or x is None: return x
    if isinstance(x, (list, tuple)): return [x[1], x[0], x[2]]
    return {0: 1, 1: 0}.get(x, x)
def ok_claims(rows): return {c["family"]: canon(c["claim"])[0] for r in rows for c in r["claims"] if c["status"] == "ok"}
# ------------------------------------------------------------------ judge (separate processes; this process only reads the labels)
def judge(claims, tag, workers=12):
    """claims {family: claim} -> {family: label}; label in 0, 1, 2, 'amb', 'weak', 'na'."""
    if not claims: return {}
    req = E.OUT + f"judge_req/{tag}.json"; ver = E.OUT + f"judge_req/{tag}.verdicts.json"; E.save([dict(family=f, claim=canon(c)[0], fixed_order=True) for f, c in claims.items()], req); t0 = time.time()
    with open(E.OUT + f"judge_req/{tag}.log", "w") as lg:
        ps = [subprocess.Popen([PY, HERE + "/dv_judge.py", "exec", req, str(workers)], env=dict(os.environ, TB_FOLD=f), stdout=lg, stderr=subprocess.STDOUT) for f in ("H1", "H2")]
        rc = [p.wait() for p in ps]
        if any(rc): raise RuntimeError(f"judge failed ({rc}); see {E.OUT}judge_req/{tag}.log")
        subprocess.run([PY, HERE + "/dv_judge.py", "verdict", req, ver], check=True, stdout=lg, stderr=subprocess.STDOUT)
    V = json.load(open(ver)); print(f"   judge {tag}: {len(V)} claims, {time.time() - t0:.0f}s", flush=True); return V
# ------------------------------------------------------------------ closed-book prior
def prior_prompt(c, base=None):
    """base: optional [p0, p1, p2], the frequencies of the three conclusions among decided random claims of the same shape on the training problems (dv_prior_base); given to an 'informed' prior."""
    q, keys = S.claim_text(c); m = "a factor of 1.2" if S.scale_of(c) == "logratio" else "0.08 SD"
    ref = "" if base is None else (f"\nFor reference: among hypotheses of this same shape (same kind of estimate and same form) drawn at random about OTHER variants, drug classes and conditions in this cohort, "
                                   f"the decided conclusions were '{keys[0]}' {100 * base[0]:.0f}%, '{keys[1]}' {100 * base[1]:.0f}%, 'none' {100 * base[2]:.0f}%. Use this as the starting point and move away from it only as far as your knowledge of this particular hypothesis justifies.\n")
    return ("You are an expert in epidemiology, clinical pharmacology and human genetics. Predict, WITHOUT access to any data, the conclusion that a large study would reach.\n\n" + E.SETTING +
            "\n\nVARIABLES AND NAMES USED BELOW:\n" + E.CARD + "\n\n" + q +
            f"\n\nHow the conclusion is decided: the estimates are computed in about 330,000 such adults from two regions. '{keys[0]}' or '{keys[1]}' is concluded only when the effect or difference is at least {m} and statistically very clear "
            f"(|z| >= 3.5, same direction in both regions); 'none' is concluded only when the study is precise enough to rule out an effect or difference of that size. Assume the study turns out to be able to decide.\n" + ref +
            f"Give your probability for each conclusion. Reply with ONE JSON object and nothing else: {{\"reason\": \"<one sentence>\", \"p\": {{\"{keys[0]}\": .., \"{keys[1]}\": .., \"none\": ..}}}}"), keys
def _prior_one(model, fam, c):
    informed = model.endswith("+base"); llm = model.split("+")[0]
    if informed:
        import dv_prior_base as PB
        with _lock:
            if "T" not in _BASE: _BASE["T"] = PB.table()
        base = _BASE["T"].get(PB.key(c), [1 / 3, 1 / 3, 1 / 3])
    p, keys = prior_prompt(c, base if informed else None)
    for k in range(3):
        o = E.chat(llm, p, temp=0.0, mx=400, seed=k)[0]; j = E._json(o)
        try:
            v = [max(0.0, float(j["p"][x])) for x in keys]
            if sum(v) > 0: return fam, [x / sum(v) for x in v]
        except Exception: pass
    return fam, None
_BASE = {}
def _orders():
    """every order in which each contrast family has been written so far (judge requests, runs, baseline pools): {family: {False, True}}."""
    import glob, collections
    seen = collections.defaultdict(set)
    def add(fam, c):
        if fam and isinstance(c, dict) and c.get("form") == "contrast": seen[fam].add(canon(c)[1])
    for f in glob.glob(E.OUT + "judge_req/*.json"):
        if f.endswith(("verdicts.json", "detail.json")): continue
        try:
            for x in json.load(open(f)):
                if not x.get("fixed_order"): add(x.get("family"), x.get("claim"))      # requests written after the fix are in the fixed order and say nothing about how the claim was first written
        except Exception: pass
    for f in glob.glob(E.OUT + "runs/*/rows/*.json") + glob.glob(E.OUT + "test/*/rows_*.json") + glob.glob(E.OUT + "*_rows.json"):
        try:
            for r in json.load(open(f)):
                for c in r["claims"]: add(c.get("family"), c.get("claim"))
        except Exception: pass
    for f in glob.glob(E.OUT + "baseline/pool_s*.json"):
        try:
            for x in json.load(open(f)):
                for c in x["claims"]: add(c.get("family"), c.get("claim"))
        except Exception: pass
    return seen
def _load(f):
    have = {}
    if os.path.exists(f):
        for l in open(f):
            try: x = json.loads(l); have[x["family"]] = x["p"]
            except Exception: pass
    return have
def prior(claims, model="q27", workers=8):
    """{family: [p0, p1, p2]} from a frozen model without data, for claims in the fixed order (see `canon`); cached per model in prior/<model>.canon.jsonl.
    The first cache (prior/<model>.jsonl, still written by loops started before the fix) stored a contrast in the order it was first written. An entry is carried over when the claim is an effect,
    or a contrast that has only ever been written in one order (then that order is known); the few contrasts written in both orders are asked again."""
    f = E.OUT + f"prior/{model}.canon.jsonl"; have = _load(f); old = _load(E.OUT + f"prior/{model}.jsonl"); claims = {fam: canon(c)[0] for fam, c in claims.items()}; carry = []
    miss = [fam for fam in claims if fam not in have]
    if miss and old:
        seen = _orders()
        for fam in miss:
            if fam not in old: continue
            c = claims[fam]
            if c["form"] == "effect": carry.append((fam, old[fam]))
            elif len(seen.get(fam, ())) == 1: carry.append((fam, orient(old[fam], next(iter(seen[fam])))))
        if carry:
            with _lock, open(f, "a") as fh:
                for fam, p in carry: have[fam] = p; fh.write(json.dumps(dict(family=fam, p=p)) + "\n")
            os.chmod(f, 0o600)
    todo = [(fam, c) for fam, c in claims.items() if fam not in have]
    if todo:
        t0 = time.time()
        with ThreadPoolExecutor(workers) as ex:
            for fam, p in ex.map(lambda x: _prior_one(model, *x), todo):
                if p is None: continue
                have[fam] = p
                with _lock, open(f, "a") as fh: fh.write(json.dumps(dict(family=fam, p=p)) + "\n")
        os.chmod(f, 0o600); print(f"   prior {model}: {len(todo)} new claims, {time.time() - t0:.0f}s", flush=True)
    return {fam: have[fam] for fam in claims if fam in have}
# ------------------------------------------------------------------ scoring
def brier(p, v): return float(sum((p[k] - (1.0 if k == v else 0.0)) ** 2 for k in range(3)))
UNI = [1 / 3, 1 / 3, 1 / 3]
def score(rows, V, PI):
    """one record per claim."""
    R = []
    for r in rows:
        for i, c in enumerate(r["claims"]):
            x = dict(pid=r["pid"], rep=r["rep"], i=i, status=c["status"], rule=(c.get("reason") or "")[:2].strip(), family=c.get("family"), r=0.0, r_np=0.0, donly=0.0, det=False, disc=False, false=False, dir_undet=False, beyond=False, null_ok=False, null_false=False, directional=False)
            if c["status"] == "ok":
                fl = canon(c["claim"])[1]; v = orient(V.get(c["family"], "na"), fl); p = c["p"]; top = int(np.argmax(p)); pi = orient(PI.get(c["family"]), fl) or UNI; det = v in (0, 1, 2)
                x.update(v=v, top=top, oracle=c["oracle"], det=det, directional=top in (0, 1), donly=float(top in (0, 1) and c["oracle"] == top), form=c["claim"]["form"], type=S.ests(c["claim"])[0]["type"], dim=(S.dims(c["claim"]) or [""])[0] if c["claim"]["form"] == "contrast" else "effect")
                if det:
                    bs, bp = brier(p, v), brier(pi, v); x.update(bs=bs, bs_prior=bp, r=bp - bs, r_np=2 / 3 - bs, prior_top=int(np.argmax(pi)), prior_right=int(np.argmax(pi)) == v,
                                                                disc=top in (0, 1) and v == top, false=top in (0, 1) and v != top, null_ok=top == 2 and v == 2, null_false=top == 2 and v != 2)
                    x["beyond"] = bool(x["disc"] and not x["prior_right"])
                else: x["dir_undet"] = top in (0, 1)
            R.append(x)
    return pd.DataFrame(R)
COUNTS = ("n_claims", "n_ok", "n_det", "n_dir", "disc", "false", "dir_undet", "beyond", "null_ok", "null_false")
def per_p(rows, sc):
    """per problem (mean over repetitions): reward and the other objectives, counts of claims by fate, cost."""
    base = pd.DataFrame([dict(pid=r["pid"], rep=r["rep"], tokens=r["tokens"], base_calls=r["base_calls"], calls=r["calls"], n_claims=r["n_claims"], answered=float(r["answered"])) for r in rows]).set_index(["pid", "rep"])
    if len(sc):
        g = sc.groupby(["pid", "rep"]); agg = pd.DataFrame(dict(reward=g.r.sum(), reward_np=g.r_np.sum(), donly=g.donly.sum(), n_ok=g.status.apply(lambda s: (s == "ok").sum()), n_det=g.det.sum(), n_dir=g.directional.sum(), disc=g.disc.sum(), false=g.false.sum(),
                                                dir_undet=g.dir_undet.sum(), beyond=g.beyond.sum(), null_ok=g.null_ok.sum(), null_false=g.null_false.sum()))
        base = base.join(agg)
    for k in ("reward", "reward_np", "donly", "n_ok", "n_det", "n_dir", "disc", "false", "dir_undet", "beyond", "null_ok", "null_false"):
        if k not in base: base[k] = 0.0
    return base.fillna(0.0).astype(float).groupby("pid").mean()
def summ(P):
    """averages per problem, and rates pooled over claims."""
    tot = P.sum(); n = len(P)
    return dict(problems=n, reward=round(P.reward.mean(), 4), reward_np=round(P.reward_np.mean(), 4), donly=round(P.donly.mean(), 3), claims=round(P.n_claims.mean(), 2), valid=round(P.n_ok.mean(), 2), decided=round(P.n_det.mean(), 2),
                discoveries=round(P.disc.mean(), 3), beyond_prior=round(P.beyond.mean(), 3), false=round(P.false.mean(), 3), undecided_directional=round(P.dir_undet.mean(), 3), null_confirmed=round(P.null_ok.mean(), 3),
                fdr_pct=round(100 * tot.false / (tot.false + tot.disc), 1) if tot.false + tot.disc > 0 else None, valid_pct=round(100 * tot.n_ok / tot.n_claims, 1) if tot.n_claims > 0 else None,
                decided_pct=round(100 * tot.n_det / tot.n_ok, 1) if tot.n_ok > 0 else None, tokens=int(P.tokens.mean()), data_queries=round(P.base_calls.mean(), 1), answered_pct=round(100 * P.answered.mean(), 1))
def _boot(A, B, f, n=4000, seed=7):
    """cluster bootstrap (clusters = entity clusters) of f(A, B) for two per-problem frames on the same problems."""
    rng = np.random.default_rng(seed); cl = np.array([E.CLUSTER[p] for p in A.index]); ix = {c: np.where(cl == c)[0] for c in np.unique(cl)}; keys = list(ix); out = []
    for _ in range(n):
        s = np.concatenate([ix[keys[i]] for i in rng.integers(0, len(keys), len(keys))]); out.append(f(A.iloc[s], B.iloc[s]))
    return np.array(out)
def compare(Pc, Pi, keys=("reward", "reward_np", "donly", "disc", "beyond", "false", "tokens")):
    """candidate minus incumbent on the same problems, with 95% and 80% paired cluster-bootstrap intervals."""
    ix = Pc.index.intersection(Pi.index); A, B = Pc.loc[ix], Pi.loc[ix]; out = {}
    for k in keys:
        f = lambda a, b, k=k: float(a[k].mean() - b[k].mean()); bs = _boot(A, B, f)
        out[k] = dict(d=round(f(A, B), 4), lo95=round(float(np.percentile(bs, 2.5)), 4), hi95=round(float(np.percentile(bs, 97.5)), 4), lo80=round(float(np.percentile(bs, 10)), 4), hi80=round(float(np.percentile(bs, 90)), 4))
    return out
OBJ = {"full": "reward", "noprior": "reward_np", "donly": "donly"}
RULE = "ACCEPT if the objective per problem improves with the lower bound of the 95% paired cluster-bootstrap interval above 0 (clusters = entity clusters). Otherwise REJECT and keep the incumbent."
def decide(cmp, mode):
    a = cmp[OBJ[mode]]; return (True, "objective improved") if a["lo95"] > 0 else (False, "no clear improvement")
def evaluate(rows, tag, prior_model="q27", need_judge=True):
    """rows of a run -> (per-claim frame, per-problem frame). Calls the judge and the prior for the claims that kept the design rules."""
    cl = ok_claims(rows); V = judge(cl, tag) if need_judge else {}; PI = prior(cl, prior_model) if need_judge else {}
    sc = score(rows, V, PI); return sc, per_p(rows, sc)
