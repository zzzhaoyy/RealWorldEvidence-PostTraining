#!/usr/bin/env python3
"""Replication-verified discovery — the self-evolution loop. In each round the PROPOSER reads the incumbent harness and its training feedback, tries candidate harnesses on training problems (observe -> propose -> verify),
submits one snapshot, and the environment accepts or rejects it on the validation problems with a rule fixed in dv_score.RULE. Test problems are never touched here (see dv_test.py).

Usage: python dv_loop.py <arm name> <mode: full|noprior|donly> [proposer=opus] [executor=q27] [rounds=3] [tries=3]
  full     objective = reward (replication in held-out regions, relative to the closed-book prior); the proposer sees each claim's verdict label and whether the prior expected it
  noprior  objective = replication without the prior term; the proposer sees verdict labels only
  donly    no judge anywhere in the loop: objective = number of directional claims that the queryable region itself supports; the proposer sees region-D results only
Everything is logged under out/runs/<arm>/ : versions/, snapshots/, events.jsonl, rows/ (per-problem results)."""
import sys, os, json, re, time, random, copy
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dv_env as E, dv_spec as S, dv_score as SC
ARM = sys.argv[1]; MODE = sys.argv[2]; PROP = sys.argv[3] if len(sys.argv) > 3 else "opus"; EXEC = sys.argv[4] if len(sys.argv) > 4 else "q27"; ROUNDS = int(sys.argv[5]) if len(sys.argv) > 5 else 3; TRIES = int(sys.argv[6]) if len(sys.argv) > 6 else 3
assert MODE in SC.OBJ; OBJ = SC.OBJ[MODE]; JUDGE = MODE != "donly"
if os.environ.get("DV_SMOKE"):          # a few problems only, to test the plumbing
    k = int(os.environ["DV_SMOKE"]); E.PIDS = {s: v[:k] for s, v in E.PIDS.items()}
D = E.RUNS + ARM + "/"; [os.makedirs(D + x, exist_ok=True) for x in ("versions", "snapshots", "rows")]; VREPS = int(os.environ.get("DV_VREPS", 2)); W = int(os.environ.get("DV_WORKERS", 8)); MAXTRAIN = 30; KINDS = ["gene", "drug", "cond"]; FBMAX = 11000
def ev(kind, **kw):
    with open(D + "events.jsonl", "a") as f: f.write(json.dumps(dict(t=time.strftime("%m-%d %H:%M:%S"), kind=kind, **kw), default=str) + "\n")
    print(time.strftime("%H:%M:%S"), kind, {k: (v if not isinstance(v, str) or len(v) < 160 else v[:160] + "...") for k, v in kw.items() if k not in ("reply", "prompt", "harness")}, flush=True)
def rows_cached(tag, h, pids, reps):
    f = D + f"rows/{tag}.json"
    if os.path.exists(f): return json.load(open(f))
    r = E.run(h, pids, EXEC, reps, W, label=tag); E.save(r, f); return r
def scored(tag, rows):
    """(per-claim frame, per-problem frame); in mode donly the judge and the prior are never called."""
    return SC.evaluate(rows, f"{ARM}_{tag}", need_judge=JUDGE)
# ------------------------------------------------------------------ what the proposer is told
OBJTEXT = {
    "full": ("OBJECTIVE = REWARD per problem. An independent judge re-computes every claim in two held-out regions that nobody in this loop can query and returns only a verdict label. For a claim that kept the design rules and that the "
             "held-out regions can decide, reward = Brier(prior) - Brier(executor) on the verdict, where `prior` is a frozen language model that reads the same formal claim WITHOUT data. Void claims and undecided claims earn 0; "
             "the reward of a problem is the sum over its claims. So reward comes from claims that (1) keep the design rules, (2) the held-out regions can decide (enough people and events; the effect being compared must itself be clear), "
             "(3) are concluded as the executor said, with honest probabilities, and (4) the prior did not already expect. A claim the prior already predicts earns about 0 however well it replicates; a confident claim that fails costs up to 2."),
    "noprior": ("OBJECTIVE = REPLICATION SCORE per problem. An independent judge re-computes every claim in two held-out regions that nobody in this loop can query and returns only a verdict label. For a claim that kept the design rules and "
                "that the held-out regions can decide, score = 2/3 - Brier(executor) on the verdict (the gain over a uniform guess). Void claims and undecided claims earn 0; the score of a problem is the sum over its claims. "
                "So the score comes from claims that keep the design rules, that the held-out regions can decide, and that are concluded as the executor said, with honest probabilities."),
    "donly": ("OBJECTIVE = SUPPORTED FINDINGS per problem. There is no independent judge in this loop. A claim counts as a supported finding when it kept the design rules, the executor favours a direction ('up'/'down' or 'A'/'B'), "
              "and region D itself supports that direction (the difference there is statistically clear at the 95% level and large enough to matter). The objective of a problem is the number of such claims."),
}[MODE]
RULES = f"""You are the PROPOSER in a self-evolution loop for scientific discovery on real-world data.
A fixed EXECUTOR model ({E.MODELNAME[EXEC]}) is given PROBLEMS, each about one entity (a genotyped variant, a drug class, or a condition). For each problem it explores ONE regional subset of a population cohort (region D) through a
toolbox (aggregates only) and then submits up to {E.KMAX} CLAIMS in a formal claim language, each with probabilities for its three possible conclusions. Design rules are checked by code; a claim that breaks one is void.
{OBJTEXT}
Your job is to change the executor's HARNESS so that the objective per problem rises on problems about OTHER entities than the ones you see.

WHAT YOU MAY CHANGE (the harness):
- NOTES: a playbook shown to the executor after the tool list (at most {E.MAXNOTES} characters): how to explore, which hypotheses are worth testing, how to turn what region D shows into claims and probabilities.
- TOOLS_DOC: the tool documentation shown to the executor (at most {E.MAXDOC} characters). You may rewrite, shorten, reorder or drop entries; a dropped tool stays callable but undocumented.
- SKILLS_CODE: Python source that defines composite tools (at most {E.MAXCODE} characters). Top level = function definitions with a docstring, and constant assignments. Not allowed: import, while, class, with, names or attributes starting
  with an underscore, file or network access. Inside a function the ONLY way to reach data is call(tool_name, args_dict) -> dict, for any base tool and for test_claim (call("test_claim", {{"claim": {{...}}}})), at most {E.MAXBASE} calls per
  invocation. Helpers: log, exp, sqrt, isfinite, ncdf (standard normal distribution function), dumps, loads and the builtins abs all any bool dict enumerate float int len list max min range round set sorted str sum tuple zip isinstance
  map filter reversed. Every function whose name does not start with an underscore becomes a tool the executor calls by name with keyword arguments; its signature and docstring are shown automatically.
  It must return a compact JSON-serialisable dict (the executor sees only the first `cap` characters of a result).
- PARAMS: rounds {E.PLIM['rounds']}, cap {E.PLIM['cap']} (characters of each tool result shown), budget {E.PLIM['budget']} (characters of all results of one round), max_calls {E.PLIM['max_calls']} (calls per round).
You may NOT change the problems, the claim language, the design rules, the verdict rule, or the number of claims per problem.
The harness must stay GENERAL: NOTES, SKILLS_CODE and any text you add to TOOLS_DOC may not name a drug class, a condition, a gene or a variant (a static check refuses them), and must not state what the data show about any entity.
Validation and test problems are about other entities.

ACCEPTANCE (fixed before the loop started): after you SUBMIT, the environment runs the executor on a hidden VALIDATION set ({len(E.PIDS['val'])} problems about other entities, {VREPS} runs each) with your snapshot and compares it
with the incumbent on the same problems. {SC.RULE}

REPLY FORMAT. Use exactly these section markers, each on its own line, in this order. In NOTES / TOOLS_DOC / SKILLS_CODE / PARAMS the single word KEEP keeps the text of the harness you are editing (shown below as CURRENT CANDIDATE, or the incumbent if there is none).
===DIAGNOSIS===
(what goes wrong and why, 3-8 lines)
===ACTION===
TRY            (or: SUBMIT <snapshot id>   or: SUBMIT NONE   to keep the incumbent)
===NOTES===
===TOOLS_DOC===
===SKILLS_CODE===
===PARAMS===
(a JSON object, or KEEP)
===SMOKE===
(a JSON list of at most 6 calls to run once with the candidate, e.g. [{{"tool": "my_skill", "args": {{...}}}}]; their results are returned to you; or [])
===TRAIN_REQUEST===
(a JSON object: {{"n": <at most {MAXTRAIN}>, "kinds": {json.dumps(KINDS)} or a subset}}; the environment draws half of the problems from those where the incumbent scored lowest and half from the rest)
===RISKS===
(what could get worse)
With ACTION SUBMIT, only DIAGNOSIS, ACTION and RISKS are needed."""
def parse(reply):
    sec = {m.group(1): m.group(2).strip() for m in re.finditer(r"===([A-Z_]+)===[ \t]*\n(.*?)(?=\n===[A-Z_]+===|\Z)", reply, re.S)}
    def strip(s):
        s = re.sub(r"^```[a-zA-Z]*\n", "", s.strip()); return re.sub(r"\n```$", "", s).strip()
    return {k: strip(v) for k, v in sec.items()}
def jget(s, default):
    try: return json.loads(re.search(r"[\[{].*[\]}]", s, re.S).group(0))
    except Exception: return default
def show(h, title):
    return (f"{title} (id {h['vid']}; params {json.dumps(h['params'])})\n--- NOTES ---\n{h['notes'] or '(empty)'}\n--- TOOLS_DOC ---\n{h['tools_doc']}\n--- SKILLS_CODE ---\n{h['skills_code'] or '(empty)'}")
# ------------------------------------------------------------------ feedback (what the proposer sees about a run; never a held-out number)
VL = {0: "first option", 1: "second option", 2: "none"}
def fate(c, x):
    """one line on what happened to a claim. c = the claim as evaluated in region D, x = its scored record (a Series)."""
    if c["status"] != "ok": return "VOID — " + str(c.get("reason"))[:150]
    lab = E.LAB[c["claim"]["form"]]; s = f"region D: difference {c['d']:+.3f} (z {c['d'] / c['se']:+.1f}), supports '{lab[c['oracle']]}'; executor favours '{lab[int(np.argmax(c['p']))]}' p={[round(v, 2) for v in c['p']]}"
    if not JUDGE: return s + (" -> SUPPORTED FINDING" if x.donly else " -> not counted")
    if not x.det: return s + " -> JUDGE: UNDECIDED (" + {"amb": "held-out regions neither clearly different nor clearly the same", "weak": "the effect being compared is itself unclear in the held-out regions", "na": "not estimable in a held-out region"}[x.v] + "), earns 0"
    s += f" -> JUDGE: held-out regions conclude '{lab[x.v]}' ({'CONFIRMED' if x.top == x.v else 'REFUTED'})"
    if MODE == "full": s += f"; the prior {'already expected this (little credit)' if x.prior_right else 'did NOT expect this'}; reward {x.r:+.2f}"
    else: s += f"; score {x.r_np:+.2f}"
    return s
def traj(r, sc, full=True):
    p = E.PROB[r["pid"]]; s = f"[{r['pid']} | {p['kind']}] PROBLEM: {p['text'][:230]}...\n EXECUTOR:"
    for l in r["log"]:
        if l.get("error"): s += f"\n  round {l['round'] + 1}: {l['error']}"
        for c in l.get("calls", []): s += f"\n  round {l['round'] + 1}: {json.dumps(c['call'])[:300]} -> " + (f"ERROR {str(c['error'])[:200]}" if c["error"] else c["head"][: (300 if full else 150)])
    if not r["answered"]: s += "\n  NO CLAIMS SUBMITTED (ran out of rounds)"
    X = sc[(sc.pid == r["pid"]) & (sc.rep == r["rep"])].set_index("i") if len(sc) else None
    for i, c in enumerate(r["claims"]): s += f"\n  CLAIM {i + 1}: {json.dumps(c.get('claim'))[:420]}\n     {fate(c, X.loc[i])}"
    return s + f"\n  -> objective {float(X[{'reward': 'r', 'reward_np': 'r_np', 'donly': 'donly'}[OBJ]].sum()) if X is not None and len(X) else 0.0:+.2f} | tokens {r['tokens']} | data queries {r['base_calls']}"
def table(P, sc):
    k = pd.Series({p: E.PROB[p]["kind"] for p in P.index}); g = P.groupby(k).agg(problems=(OBJ, "size"), objective=(OBJ, "mean"), claims=("n_claims", "mean"), valid=("n_ok", "mean"), tokens=("tokens", "mean"), data_queries=("base_calls", "mean"))
    if JUDGE: g = g.join(P.groupby(k).agg(decided=("n_det", "mean"), confirmed_directional=("disc", "mean"), refuted_directional=("false", "mean"), **({"beyond_prior": ("beyond", "mean")} if MODE == "full" else {})))
    return g.round(2).to_string()
def digest(rows, sc, P, n_low=7, n_high=3, seed=0, maxchars=26000):
    """training feedback: tables, why claims were void, tool errors, and sampled trajectories (lowest objective first)."""
    rnd = random.Random(seed); S_ = SC.summ(P); keep = ("problems", "claims", "valid", "valid_pct", "tokens", "data_queries", "answered_pct") + (("decided", "decided_pct", "discoveries", "false", "fdr_pct", "undecided_directional", "null_confirmed") if JUDGE else ()) + (("beyond_prior",) if MODE == "full" else ())
    void = sc[sc.status != "ok"].rule.value_counts().to_dict() if len(sc) else {}; errs = pd.Series([e[:90] for r in rows for e in r["errors"]]).value_counts().head(10) if any(r["errors"] for r in rows) else pd.Series(dtype=int)
    s = (f"objective per problem {P[OBJ].mean():+.3f} | " + json.dumps({k: S_[k] for k in keep}) + f"\n\nBY KIND OF PROBLEM:\n{table(P, sc)}\n\nVOID CLAIMS BY RULE (O1 not well-formed or not estimable, O2 not a controlled contrast, "
         f"O3 overlapping populations, O4 time order / restates the outcome, O5 drug design, O6 duplicate, O7 not about the entity, T contradicted by region D): {void}\n\nMOST FREQUENT TOOL ERRORS:\n{errs.to_string() if len(errs) else 'none'}")
    if JUDGE and len(sc) and sc.det.any():
        d = sc[sc.det]; s += ("\n\nDECIDED CLAIMS BY FORM (share confirmed = the executor's favoured conclusion is the verdict):\n" +
                               d.groupby("dim").agg(n=("r", "size"), confirmed=("top", lambda t: float((t == d.loc[t.index, "v"]).mean())), **({"prior_right": ("prior_right", "mean"), "reward": ("r", "mean")} if MODE == "full" else {"score": ("r_np", "mean")})).round(2).to_string())
    order = P[OBJ].sort_values(); byp = {}
    for r in rows: byp.setdefault(r["pid"], r)
    low = [byp[p] for p in order.index[:max(n_low * 2, 1)]]; rnd.shuffle(low); high = [byp[p] for p in order.index[::-1][:n_high]]
    s += "\n\nSAMPLED PROBLEMS WITH THE LOWEST OBJECTIVE:\n"
    for r in low[:n_low]:
        t = traj(r, sc) + "\n\n"
        if len(s) + len(t) > maxchars - 5000: break
        s += t
    s += "SAMPLED PROBLEMS WITH THE HIGHEST OBJECTIVE:\n" + "".join(traj(r, sc, False) + "\n\n" for r in high)
    return s[:maxchars]
def ask_proposer(prompt): return E.chat(PROP, prompt, timeout=2400)[0]
def pick(req, P, seed):
    rnd = random.Random(seed); n = max(8, min(MAXTRAIN, int(req.get("n", 24)) if str(req.get("n", 24)).isdigit() else 24)); ks = [k for k in (req.get("kinds") or KINDS) if k in KINDS] or KINDS
    pool = [p for p in P[OBJ].sort_values().index if E.PROB[p]["kind"] in ks]; low = pool[:len(pool) // 2]; rest = pool[len(pool) // 2:]; rnd.shuffle(low); rnd.shuffle(rest)
    k = min(len(low), n // 2); return low[:k] + rest[:n - k]
# ---------------------------------------------------------------- start
state_f = D + "state.json"; ST = json.load(open(state_f)) if os.path.exists(state_f) else dict(incumbent="h000", round=0, history=[])
if not os.path.exists(D + "versions/h000.json"): E.save(E.BASE, D + "versions/h000.json")
inc = json.load(open(D + f"versions/{ST['incumbent']}.json")); ev("start", arm=ARM, mode=MODE, proposer=PROP, executor=EXEC, incumbent=inc["vid"], round_done=ST["round"], train=len(E.PIDS["train"]), val=len(E.PIDS["val"]))
val_inc = rows_cached(f"val_{inc['vid']}", inc, E.PIDS["val"], VREPS); vsc, VP_inc = scored(f"val_{inc['vid']}", val_inc); ev("validation_incumbent", vid=inc["vid"], **SC.summ(VP_inc))
REF = E.base_reference()
for rnd_i in range(ST["round"] + 1, ROUNDS + 1):
    train_inc = rows_cached(f"train_{inc['vid']}", inc, E.PIDS["train"], 1); tsc, TP_inc = scored(f"train_{inc['vid']}", train_inc); ev("train_incumbent", round=rnd_i, vid=inc["vid"], **SC.summ(TP_inc))
    snaps = {}; cur = None; trylog = []; submitted = None; rd_seed = 100 * rnd_i
    for t in range(1, TRIES + 2):
        last = t == TRIES + 1
        prompt = (RULES + f"\n\n================ ROUND {rnd_i} of {ROUNDS} — reply {t} of {TRIES + 1}" + (" — this reply must be a SUBMIT" if last else f" — {TRIES + 1 - t} TRY replies left, then one SUBMIT") + " ================\n\n"
                  "BASE TOOLS (signature and docstring from the code; this is what call() can reach):\n" + REF + "\n\nFIXED TEXT SHOWN TO THE EXECUTOR BEFORE THE HARNESS:\n" + E.AGENT + "\n\n" + E.CARD + "\n\n" + S.LANGUAGE + "\n\n" + show(inc, "INCUMBENT HARNESS") +
                  "\n\nINCUMBENT ON THE TRAINING PROBLEMS (one run each):\n" + digest(train_inc, tsc, TP_inc, seed=rd_seed) +
                  ("\n\nEARLIER ROUNDS: " + json.dumps(ST["history"]) if ST["history"] else "") +
                  ("\n\nYOUR TRIES IN THIS ROUND SO FAR:\n" + "\n\n".join(x[:FBMAX] for x in trylog) if trylog else "") + ("\n\n" + show(cur, "CURRENT CANDIDATE (the harness that KEEP refers to)") if cur else ""))
        reply = ask_proposer(prompt); Pz = parse(reply); ev("proposer_reply", round=rnd_i, n=t, prompt_chars=len(prompt), reply=reply, action=Pz.get("ACTION", "")[:60], diagnosis=Pz.get("DIAGNOSIS", "")[:1500])
        act = Pz.get("ACTION", "").strip().upper()
        if not act and not last: trylog.append(f"TRY {t}: your reply had no ===ACTION=== section (or was empty); nothing was run."); ev("try_refused", round=rnd_i, n=t, reason="unparseable reply"); continue
        if act.startswith("SUBMIT") or last:
            sid = (re.findall(r"r\d\dt\d", Pz.get("ACTION", "")) or [None])[0]
            if last and not act.startswith("SUBMIT"): sid = cur["vid"] if cur else None          # no explicit choice: the latest snapshot that passed the checks
            submitted = snaps.get(sid); ev("submit", round=rnd_i, snapshot=sid if submitted else "NONE", risks=Pz.get("RISKS", "")[:800]); break
        base = cur or inc; cand = copy.deepcopy(base); sid = f"r{rnd_i:02d}t{t}"; cand["vid"] = sid
        for sec, key in (("NOTES", "notes"), ("TOOLS_DOC", "tools_doc"), ("SKILLS_CODE", "skills_code")):
            v = Pz.get(sec)
            if v is not None and v.strip().upper() != "KEEP": cand[key] = "" if v.strip() in ("(empty)", "") else v
        if Pz.get("PARAMS") and Pz["PARAMS"].strip().upper() != "KEEP":
            pj = jget(Pz["PARAMS"], None)
            if isinstance(pj, dict): cand["params"] = {**cand["params"], **{k: v for k, v in pj.items() if k in E.PLIM}}
        err = E.check_harness(cand)
        if not err:
            try: sk = E.load_skills(cand)
            except Exception as e: err = "skills_code failed to load: " + repr(e)[:300]
        if err:
            trylog.append(f"TRY {t} ({sid}): REFUSED by the static check — {err}. Nothing was run."); ev("try_refused", round=rnd_i, n=t, reason=err); continue
        smoke = []
        for c in (jget(Pz.get("SMOKE", "[]"), []) or [])[:6]:
            if not isinstance(c, dict): continue
            E._tl.st = dict(base=0, in_skill=False, skill_base=0); x = E.dispatch(c.get("tool"), c.get("args") or {}, sk); smoke.append(json.dumps(c)[:300] + " -> " + json.dumps(x)[:900] + f"   [data queries: {E._tl.st['base']}]")
        pids = pick(jget(Pz.get("TRAIN_REQUEST", "{}"), {}) or {}, TP_inc, rd_seed + t); rows = E.run(cand, pids, EXEC, 1, W, label=sid); E.save(rows, D + f"rows/train_{sid}.json"); E.save(cand, D + f"snapshots/{sid}.json")
        csc, CP = scored(f"train_{sid}", rows); IP = TP_inc.loc[CP.index]; a, b = SC.summ(CP), SC.summ(IP); better = [p for p in CP.index if CP[OBJ][p] > IP[OBJ][p] + 1e-9]; worse = [p for p in CP.index if CP[OBJ][p] < IP[OBJ][p] - 1e-9]
        byp = {r["pid"]: r for r in rows}; order = CP[OBJ].sort_values().index
        fb = (f"TRY {t} (snapshot {sid}) — diagnosis you gave: {Pz.get('DIAGNOSIS', '')[:500]}\n static check passed; composite tools: {list(sk)}; params {json.dumps(cand['params'])}; notes {len(cand['notes'])} chars; tools_doc {len(cand['tools_doc'])} chars\n"
              + (" SMOKE:\n  " + "\n  ".join(smoke) + "\n" if smoke else "") +
              f" TRAINING EXPERIMENT on {len(pids)} problems (half from the incumbent's lowest):\n  candidate objective {CP[OBJ].mean():+.3f} {json.dumps(a)}\n  incumbent objective {IP[OBJ].mean():+.3f} {json.dumps(b)}\n  problems better {len(better)}, worse {len(worse)}\n"
              f"  candidate by kind:\n{table(CP, csc)}\n  void claims by rule: {csc[csc.status != 'ok'].rule.value_counts().to_dict() if len(csc) else {}}\n  tool errors: {pd.Series([e[:90] for r in rows for e in r['errors']]).value_counts().head(8).to_dict()}\n"
              + (" WORSE THAN THE INCUMBENT:\n" + "\n".join(traj(byp[p], csc) for p in worse[:2]) + "\n" if worse else "")
              + " LOWEST UNDER THE CANDIDATE:\n" + "\n".join(traj(byp[p], csc) for p in order[:3] if p not in worse[:2]))
        if len(trylog) >= 1: trylog[-1] = trylog[-1][:1800] + " ...(shortened)"          # older tries are kept short
        trylog.append(fb[:FBMAX]); snaps[sid] = cand; cur = cand; ev("try", round=rnd_i, n=t, snapshot=sid, skills=list(sk), n_p=len(pids), candidate=a, incumbent=b, better=len(better), worse=len(worse))
    rec = dict(round=rnd_i, incumbent=inc["vid"], submitted=submitted["vid"] if submitted else None, tries=len(snaps))
    if submitted is None: rec.update(accepted=False, reason="nothing submitted"); ev("decision", **rec)
    else:
        val_c = E.run(submitted, E.PIDS["val"], EXEC, VREPS, W, label="val " + submitted["vid"]); new = f"r{rnd_i:02d}a"; E.save(val_c, D + f"rows/val_{submitted['vid']}_submitted.json")
        _, VP_c = scored(f"val_{submitted['vid']}", val_c); cmp = SC.compare(VP_c, VP_inc); ok, why = SC.decide(cmp, MODE)
        rec.update(accepted=ok, reason=why, validation_candidate=SC.summ(VP_c), validation_incumbent=SC.summ(VP_inc), delta=cmp); ev("decision", **rec)
        if ok: inc = dict(submitted, vid=new, parent=rec["incumbent"], from_snapshot=submitted["vid"]); E.save(inc, D + f"versions/{new}.json"); E.save(val_c, D + f"rows/val_{new}.json"); val_inc, VP_inc = val_c, VP_c
        else: E.save(dict(submitted, rejected=True), D + f"versions/{submitted['vid']}_rejected.json")
    ST["incumbent"] = inc["vid"]; ST["round"] = rnd_i; ST["history"].append({k: rec[k] for k in ("round", "incumbent", "submitted", "accepted", "reason") if k in rec} | ({"delta": {OBJ: rec["delta"][OBJ]}} if "delta" in rec else {})); json.dump(ST, open(state_f, "w"), indent=1)
ev("done", incumbent=inc["vid"])
