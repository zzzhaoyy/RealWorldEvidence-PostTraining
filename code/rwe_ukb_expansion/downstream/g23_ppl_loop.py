#!/usr/bin/env python3
"""Perplexity-based selection inside a question type (development attempts, 2026-12-12, request: choose the training questions by perplexity among data of the same size and type).
Same loop, pool, budget (4 rounds of 300), training recipe, development test and file names (g_<ARM>_s<seed>_*) as the development arm BAL of
g20_loop.py, and the SAME allocation across types (equal per type). Only the draw INSIDE a type changes. The pool is treated as fully labelled here
(the answer of every pool question is known when the selection is made), which is the setting of HBO, not the answer-budget setting.
NLL = -log p(cohort answer) of the current model over the three answers, position-free; perplexity = exp(NLL). Round 1 uses the untrained model.
  PPLH  highest perplexity first (hard-example mining)
  PPLS  drawn with probability proportional to NLL
  PPLB  as PPLS, but the answers (first / second / no clear difference) keep their pool shares inside the type
  PPLL  lowest perplexity first (control)
  PPLR  drawn with probability proportional to perplexity now / perplexity of the untrained model (HBO's local reward, per question)
  PPLE  drawn with probability proportional to the entropy of the model's three answers (needs no cohort answer)
  PPLA  (added 13:55 after round 1 of PPLS: it gained on types the model gets wrong and fell below chance on types it gets right) each draw is by NLL
        with probability lambda_t = clip(2 * error_t - 1, 0, 1) and uniform otherwise; error_t = forced-choice error of the current model on the
        directional pool questions of the type. Uniform where the model's rule is right, by perplexity where it is wrong.
  PPLX  each draw is by NLL with probability 0.5 and uniform otherwise, in every type (control for PPLA)
  PPLT  as PPLA with a threshold: every draw by NLL in a type with error_t above 0.5, uniform in the other types
g20_loop.py is frozen (two pre-registered grids hash it), so it is executed from source with five asserted substitutions and is not edited."""
import os, sys
H = os.path.dirname(os.path.abspath(__file__)) + "/"; PARMS = ("PPLH", "PPLS", "PPLB", "PPLL", "PPLR", "PPLE", "PPLA", "PPLX", "PPLT")
src = open(H + "g20_loop.py").read()
SETUP = '''    if a.arm in PARMS:
        src_name = "g_pool_base" if r == 1 else f"{TAG}_r{r - 1}_pool"
        if a.dry and not os.path.exists(H + f"out/{src_name}.json"): src_name = "g_pool_base"
        LN = logp(src_name); fc, th = answers(src_name)
        if r == 1: L0 = LN; GOLD = np.array([x["gold"] for x in POOL]); QG = {t: np.bincount(GOLD[BYT[t]], minlength=3) / len(BYT[t]) for t in TYPES}
        NLL = -LN[np.arange(len(POOL)), GOLD]; NLL0 = -L0[np.arange(len(POOL)), GOLD]; ENT = -(np.exp(LN) * LN).sum(1)
        assert np.isfinite(NLL).all() and np.isfinite(ENT).all()
        ET = {t: float(np.mean([fc[i] != POOL[i]["gold"] for i in BYT[t] if POOL[i]["gold"] != 2])) for t in TYPES}
        LAM = {t: (0.5 if a.arm == "PPLX" else float(ET[t] > 0.5) if a.arm == "PPLT" else float(np.clip(2 * ET[t] - 1, 0.0, 1.0))) for t in TYPES}
        def pdraw(t):
            """one remaining question of type t by the arm's rule (rem[t] is shuffled, so ties break at random)"""
            ix = np.array(rem[t])
            if a.arm == "PPLH": i = int(ix[int(np.argmax(NLL[ix]))])
            elif a.arm == "PPLL": i = int(ix[int(np.argmin(NLL[ix]))])
            elif a.arm in ("PPLA", "PPLX", "PPLT"):
                if rng.random() < LAM[t]: w = NLL[ix] + 0.01; i = int(ix[int(rng.choice(len(ix), p=w / w.sum()))])
                else: i = int(ix[int(rng.integers(len(ix)))])
            else:
                if a.arm == "PPLB":
                    got = np.bincount(GOLD[[j for j in chosen + batch if POOL[j]["meta"]["type"] == t]], minlength=3) if (chosen or batch) else np.zeros(3)
                    need = QG[t] * (got.sum() + 1) - got; need[[g for g in range(3) if not (GOLD[ix] == g).any()]] = -np.inf; ix = ix[GOLD[ix] == int(np.argmax(need))]
                w = {"PPLS": NLL[ix] + 0.01, "PPLB": NLL[ix] + 0.01, "PPLR": np.clip(np.exp(NLL[ix] - NLL0[ix]), 0.05, 3.0), "PPLE": ENT[ix] + 0.01}[a.arm]
                i = int(ix[int(rng.choice(len(ix), p=w / w.sum()))])
            rem[t].remove(i); return i
'''
SELECT = '''    elif a.arm in PARMS:
        have = collections.Counter(POOL[i]["meta"]["type"] for i in chosen)
        while len(batch) < a.batch:
            avail = [t for t in TYPES if rem[t]]; lo = min(have[t] for t in avail); c = [t for t in avail if have[t] == lo]; t = c[int(rng.integers(len(c)))]
            batch.append(pdraw(t)); have[t] += 1; alloc[t] += 1
        bg = GOLD[batch]; pool_none = float(np.mean([QG[t][2] for t in TYPES]))
        est = dict(mean_nll_batch=round(float(NLL[batch].mean()), 3), mean_nll_pool=round(float(np.mean([NLL[BYT[t]].mean() for t in TYPES])), 3),
                   model_wrong_in_batch_pct=round(100 * float(np.mean([fc[i] != POOL[i]["gold"] for i in batch if POOL[i]["gold"] != 2])), 1),
                   model_wrong_in_pool_pct=round(100 * float(np.mean([np.mean([fc[i] != POOL[i]["gold"] for i in BYT[t] if POOL[i]["gold"] != 2]) for t in TYPES])), 1),
                   none_in_batch_pct=round(100 * float((bg == 2).mean()), 1), none_in_pool_pct=round(100 * pool_none, 1),
                   first_option_among_directional_batch_pct=round(100 * float((bg[bg != 2] == 0).mean()), 1))
        if a.arm in ("PPLA", "PPLX", "PPLT"): est = dict(est, types_with_perplexity_draws=int(sum(v > 0 for v in LAM.values())), mean_lambda=round(float(np.mean(list(LAM.values()))), 3), largest_lambda={t: round(v, 2) for t, v in sorted(LAM.items(), key=lambda kv: -kv[1])[:6]})
        print("  selection", est, flush=True)
'''
SUBS = [('choices=["DEF", "DEFU", "BALU", "HBOS", "ONE", "ANTI", "BAL", "PROP", "HARD", "DEFPERM"]', 'choices=list(PARMS)'),
        ('    if a.arm == "HBOS":\n        LN = logp(src_name)', SETUP + '    if a.arm == "HBOS":\n        LN = logp(src_name)'),
        ('    elif a.arm == "PROP":', SELECT + '    elif a.arm == "PROP":'),
        ('need_pool=(a.arm in ("DEF", "DEFU", "BALU", "HBOS", "ANTI", "HARD") and r < a.rounds)', 'need_pool=(r < a.rounds)'),
        ('answers_from=(src_name if a.arm in ("DEF", "DEFU", "BALU", "HBOS", "ONE", "ANTI", "HARD") else None)', 'answers_from=src_name')]
for old, new in SUBS:
    assert src.count(old) == 1, (src.count(old), old[:70]); src = src.replace(old, new)
keep = []; i = 1
while i < len(sys.argv):
    if sys.argv[i] in ("--arm", "--seed"): keep += sys.argv[i:i + 2]; i += 2
    elif sys.argv[i] == "--dry": keep.append("--dry"); i += 1
    else: raise SystemExit("only --arm, --seed, --dry are accepted (4 rounds of 300, development test)")
assert "--arm" in keep and "--seed" in keep and keep[keep.index("--seed") + 1] in ("0", "1")
if "--dry" not in keep:   # the same run may be listed in several queue lanes: the first lane to reach it claims it, the others do nothing
    tag = "g_%s_s%s" % (keep[keep.index("--arm") + 1], keep[keep.index("--seed") + 1]); os.makedirs(H + "queue/claims", exist_ok=True)
    try: os.mkdir(H + "queue/claims/" + tag)
    except FileExistsError: print(tag, "is already claimed by another lane, nothing to do"); raise SystemExit(0)
sys.argv = [H + "g20_loop.py"] + keep + ["--rounds", "4", "--batch", "300", "--steps", "300"]
exec(compile(src, H + "g20_loop.py", "exec"), {"__name__": "__main__", "__file__": H + "g20_loop.py", "PARMS": PARMS})
