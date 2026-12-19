#!/usr/bin/env python3
"""Deficit-guided evidence acquisition, step 2: the acquisition loop and its controls (2026-12-12). Design fixed BEFORE the first run.

Setting. The cohort can answer any question of the pool (suite_gpool.json, 27 rule-defined types, training entities only), and every released answer costs one unit
of a budget. A strategy asks for B = 300 questions per round, R = 4 rounds (1,200 released answers). After each round a model is trained FROM THE BASE MODEL on
all answers released so far (300 steps, the settings of the paper's controlled experiments) and tested on the typed test of unseen entities (suite_gtest.json),
so every arm gives a curve over 300 / 600 / 900 / 1,200 released answers.

Arms
  DEF    (ours) test-then-train. A released answer is first used as a test of the current model, then as training data. Within a round the questions are requested
         in mini-batches of 30. For each type t the error rate of the current model's closed-book answer is estimated from the answers released in this round
         (and a quarter of the counts of the round before): e_t = (wrong_t + 4 e_all) / (n_t + 4), e_all = pooled error rate. Only answers with a direction count;
         'wrong' = the model's forced choice between the two named options (position-free) is not the cohort's. The next mini-batch is spread over the types in
         proportion to e_t^2, with 20% of it spread evenly (floor). Questions inside a type are drawn at random: nothing about a single question is used.
  DEFU   (ours, two levels; added 2026-12-12 00:55 after seeing only that the untrained model's errors inside a type sit on a few option labels, e.g. the
         outcome 'any_cancer' in one-entity disease-course questions) DEF across types, and INSIDE a type questions are no longer drawn evenly. For every
         option label o of the type that is not the varying entity (a target, a group of people, a direction word):
             belief b_o   = how often the current model picks o when o is offered, over ALL pool questions of the type (the model's answers cost nothing)
             evidence v_o = (wins of o among the answers released so far + 0.5) / (times offered + 1)
         A question is drawn with weight 0.01 + mean over its two options of (b_o - v_o)^2. Nothing about the question's own answer is used. Two-entity types
         (the options are the entities) keep the even draw.
  BALU   (added with DEFU) BAL across types, the DEFU draw inside a type. BALU against BAL isolates what the draw inside a type adds; DEFU against DEF the same.
  HBOS   (added 2026-12-12 01:20, question raised: the signals of HBO, Wang et al., ICLR 2026, arXiv 2505.12300, can be used) the DEFU loop with the
         two signals of HBO in place of ours, computed only on released answers that the current model was tested on BEFORE training on them:
           across types (HBO's global reward, the gradient norm of the loss on a batch of the subset): q_t = mean of ||p - y||_2 over the released answers of
             the type, p = the model's position-free probabilities of the three answers, y = the cohort's answer (the part of the gradient norm that sits at
             the output; 'no clear difference' answers count, unlike DEF). Shares as in DEF: q_t shrunk to the pooled mean, squared, 20% floor.
           inside a type (HBO's local reward, perplexity of the current model over perplexity of the initial model): for every option label o,
             r_o = exp(mean over released answers that offer o of [NLL_now - NLL_initial]), shrunk to 1 with two pseudo-observations, clipped to [0.05, 3];
             a question is drawn with weight = mean of r_o over its two options. Labels the training has not helped, or has made worse, are drawn more.
         In round 1 the current model is the initial one, so every r_o is 1 and the draw inside a type is even. HBO itself adapts inside one training run
         with two small actor networks and difficulty groups that need every label; neither exists here, so this arm is 'HBO signals', not HBO.
  ONE    the same allocation, but the errors are always those of the UNTRAINED model (no loop): what the re-diagnosis after each round adds.
  ANTI   the same loop with weights (1 - e_t)^2: budget goes to the types the model is best at (opposite strategy).
  BAL    the same number of questions from every type (no diagnosis).
  PROP   questions drawn at random from the pool (types in proportion to what the generator produces).
  HARD   item level, oracle-informed: each round 300 of the remaining pool questions that the current model answers wrongly (three-option answer), whatever
         their type. It needs every answer of the pool to choose, so it is not budget-fair; it tests the LEVEL at which weakness is targeted.
  DEFPERM  label control: the final DEF set (1,200) with answers permuted among questions of the same type that name the same two options (keeps what can be
         known without the varying entity or target); one model.
Seeds: the seed sets the draw of questions and the training seed. Everything a strategy uses comes from training entities; the test is read only by g30_report.py.

Usage (inside a queue lane, the lane sets the card): python g20_loop.py --arm DEF --seed 0
Outputs: train/g_<arm>_s<seed>_r<r>.json, runs/g_<arm>_s<seed>_r<r>/, out/g_<arm>_s<seed>_r<r>_test.json (+ _pool.json), out/g_<arm>_s<seed>_sel.json"""
import json, os, sys, argparse, subprocess, hashlib, collections, random
ENV0 = dict(os.environ)   # the environment before numpy is imported here: numpy's MKL sets MKL_THREADING_LAYER, which breaks torch in a child process
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; PY = sys.executable; TR = H + "../cpt_focus_v1/why_cpt/train_ablation.py"; M7 = "/path/to/scratch/models/Qwen2.5-7B-Instruct"
ap = argparse.ArgumentParser(); ap.add_argument("--arm", required=True, choices=["DEF", "DEFU", "BALU", "HBOS", "ONE", "ANTI", "BAL", "PROP", "HARD", "DEFPERM"]); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--rounds", type=int, default=4); ap.add_argument("--batch", type=int, default=300); ap.add_argument("--steps", type=int, default=300); ap.add_argument("--dry", action="store_true"); ap.add_argument("--conf", action="store_true"); a = ap.parse_args()
MINI, FLOOR, KAPPA, DECAY = 30, 0.2, 4.0, 0.25
POOL = json.load(open(H + "suite_gpool.json")); TYPES = json.load(open(H + "out/g_types.json"))["types"]; IDX = {x["id"]: i for i, x in enumerate(POOL)}
BYT = collections.defaultdict(list)
for i, x in enumerate(POOL): BYT[x["meta"]["type"]].append(i)
# --conf (audit R06 / N1 / N4, 2026-12-12): the confirmatory run. Same pool and loop; evaluated on suite_gconf.json (VALIDATION entities, g11_build_confirm.py) and never on
# the development test; names gc_*; arm ONE discounts the earlier counts like DEF, so that DEF minus ONE is the re-diagnosis alone.
PRE = "gc" if a.conf else "g"; TEST_SUITE = "suite_gconf.json" if a.conf else "suite_gtest.json"
TAG = f"{PRE}_{a.arm}_s{a.seed}"
def _opts(x): L = x["messages"][1]["content"].split("\n\nOptions:\n", 1)[1].split("\n\n")[0].split("\n"); return (L[0][3:], L[1][3:])
OPT = [_opts(x) for x in POOL]; UNIT_TYPES = {t for t in TYPES if not t.startswith("col|")}   # types whose options are not the varying entity
def seed_int(*k): return int(hashlib.blake2b("|".join(map(str, k)).encode(), digest_size=6).hexdigest(), 16)
def answers(name):
    """position-free scores of one model on the pool -> (forced choice between the two named options, three-option answer) per pool index"""
    d = json.load(open(H + f"out/{name}.json")); fc = {}; th = {}
    for id_, s0 in zip(d["ids"], d["s0"]):
        v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); fc[IDX[id_]] = int(v[:2].argmax()); th[IDX[id_]] = int(v.argmax())
    assert len(fc) == len(POOL); return fc, th
def logp(name):
    """position-free log-probabilities of the three answers per pool index (mean of the two option orders, renormalised)"""
    d = json.load(open(H + f"out/{name}.json")); L = np.zeros((len(POOL), 3))
    for id_, s0 in zip(d["ids"], d["s0"]):
        v = (np.array(s0[:3]) + np.array(d["s1"][id_][:3])) / 2; L[IDX[id_]] = v - np.log(np.exp(v).sum())
    return L
def run(cmd):
    print("+", " ".join(cmd), flush=True)
    if not a.dry: subprocess.run(cmd, check=True, env=ENV0)
def train_rows(ix): return [dict(id=POOL[i]["id"], cohort="ukb", type=POOL[i]["meta"]["type"], family=POOL[i]["meta"]["family"], gold=POOL[i]["gold"], source_split="train",
                                 messages=POOL[i]["messages"][:2] + [{"role": "assistant", "content": "ABC"[POOL[i]["gold"]]}]) for i in ix]
def fit_eval(r, rows, need_pool):
    f = H + f"train/{TAG}_r{r}.json"
    if a.dry: return
    if not os.path.exists(f): json.dump(rows, open(f, "w"))
    else: assert [x["id"] for x in json.load(open(f))] == [x["id"] for x in rows], "existing training file differs"
    out = H + f"runs/{TAG}_r{r}"
    run([PY, TR, "--stage", "sft", "--data", f, "--out", out, "--model", M7, "--seed", str(a.seed), "--batch-size", "32", "--gradient-accumulation", "1", "--lr", "1e-4", "--epochs", "6", "--max-steps", str(a.steps)])
    run([PY, H + "d10_eval.py", "--name", f"{TAG}_r{r}_test", "--adapter", out + "/adapter", "--suite", H + TEST_SUITE, "--bs", "48"])
    if need_pool: run([PY, H + "d10_eval.py", "--name", f"{TAG}_r{r}_pool", "--adapter", out + "/adapter", "--suite", H + "suite_gpool.json", "--bs", "48"])
def spread(n, share, cap, rng):
    """n questions over the types by share (dict type -> weight), never more than cap[type]"""
    out = collections.Counter(); left = n
    while left > 0:
        ts = [t for t in share if cap[t] - out[t] > 0 and share[t] > 0]
        if not ts: ts = [t for t in share if cap[t] - out[t] > 0]
        if not ts: break
        p = np.array([max(share[t], 1e-9) for t in ts]); p = p / p.sum(); c = rng.multinomial(left, p); left = 0
        for t, k in zip(ts, c):
            k = int(k); room = cap[t] - out[t]; out[t] += min(k, room); left += max(0, k - room)
    return out

if a.arm == "DEFPERM":
    src = json.load(open(H + f"train/{PRE}_DEF_s{a.seed}_r{a.rounds}.json")); rng = random.Random(seed_int("perm", a.seed)); G = collections.defaultdict(list)
    def opts(r): L = r["messages"][1]["content"].split("\n\nOptions:\n", 1)[1].split("\n\n")[0].split("\n"); return [L[0][3:], L[1][3:]]
    for k, r in enumerate(src): G[(r["type"], frozenset(opts(r)))].append(k)
    rows = [dict(r, messages=[dict(m) for m in r["messages"]]) for r in src]; same = 0; single = 0
    for key in sorted(G, key=lambda z: (z[0], sorted(z[1]))):
        ix = G[key]; win = [(opts(src[k])[src[k]["gold"]] if src[k]["gold"] != 2 else None) for k in ix]; p = win[:]; rng.shuffle(p); single += len(ix) == 1
        for k, w in zip(ix, p):
            g = 2 if w is None else opts(src[k]).index(w); same += g == src[k]["gold"]; rows[k]["gold"] = g; rows[k]["messages"][-1]["content"] = "ABC"[g]
    print(dict(rows=len(rows), groups=len(G), rows_in_groups_of_one=single, same_as_truth_pct=round(100 * same / len(rows), 1)))
    if not a.dry: json.dump(dict(rows=len(rows), groups=len(G), rows_in_groups_of_one=single, same_as_truth_pct=round(100 * same / len(rows), 1)), open(H + f"out/{TAG}_sel.json", "w"), indent=1)
    fit_eval(a.rounds, rows, False); raise SystemExit

chosen = []; taken = set(); log = []; cnt = {t: [0.0, 0.0] for t in TYPES}   # per type [wrong, n] of the current model on released directional answers
for r in range(1, a.rounds + 1):
    rng = np.random.default_rng(seed_int(a.arm, a.seed, r)); cap = {t: len([i for i in BYT[t] if i not in taken]) for t in TYPES}; rem = {t: [i for i in BYT[t] if i not in taken] for t in TYPES}
    for t in TYPES: rng.shuffle(rem[t])
    batch = []; alloc = collections.Counter()
    if a.arm in ("DEF", "DEFU", "BALU", "HBOS", "ONE", "ANTI", "HARD"):
        src_name = "g_pool_base" if (r == 1 or a.arm == "ONE") else f"{TAG}_r{r - 1}_pool"
        if a.dry and not os.path.exists(H + f"out/{src_name}.json"): src_name = "g_pool_base"
        fc, th = answers(src_name)
    if a.arm in ("DEFU", "BALU"):
        if r == 1: EV = collections.defaultdict(lambda: [0.0, 0.0])   # (type, option) -> [wins, times offered] among released directional answers, all rounds
        off = collections.defaultdict(lambda: [0.0, 0.0])
        for i, x in enumerate(POOL):
            t = x["meta"]["type"]
            if t in UNIT_TYPES:
                for k in (0, 1): off[(t, OPT[i][k])][0] += fc[i] == k; off[(t, OPT[i][k])][1] += 1
        BEL = {k: v[0] / v[1] for k, v in off.items()}
        def gap2(t, o): w, n = EV[(t, o)]; return (BEL[(t, o)] - (w + 0.5) / (n + 1.0)) ** 2
        def draw(t):
            if t not in UNIT_TYPES: return rem[t].pop()
            w = np.array([0.01 + 0.5 * (gap2(t, OPT[i][0]) + gap2(t, OPT[i][1])) for i in rem[t]]); return rem[t].pop(int(rng.choice(len(rem[t]), p=w / w.sum())))
    if a.arm == "HBOS":
        LN = logp(src_name)
        if r == 1: L0 = LN; PR = collections.defaultdict(lambda: [0.0, 0.0])   # (type, option) -> [sum of NLL_now - NLL_initial, n] on answers tested before training on them
        else: PR = collections.defaultdict(lambda: [0.0, 0.0], {k: [DECAY * v[0], DECAY * v[1]] for k, v in PR.items()})
        def ratio(t, o): sm, n = PR[(t, o)]; return float(np.clip(np.exp(sm / (n + 2.0)), 0.05, 3.0))
        def draw(t):
            if t not in UNIT_TYPES: return rem[t].pop()
            w = np.array([0.5 * (ratio(t, OPT[i][0]) + ratio(t, OPT[i][1])) for i in rem[t]]); return rem[t].pop(int(rng.choice(len(rem[t]), p=w / w.sum())))
        cnt = {t: [DECAY * cnt[t][0], DECAY * cnt[t][1]] for t in TYPES}
        while len(batch) < a.batch:
            W, N = sum(c[0] for c in cnt.values()), sum(c[1] for c in cnt.values()); e_all = (W + 0.5) / (N + 1.0)
            e = {t: (cnt[t][0] + KAPPA * e_all) / (cnt[t][1] + KAPPA) for t in TYPES}; w = {t: e[t] ** 2 for t in TYPES}
            avail = [t for t in TYPES if rem[t]]; tot = sum(w[t] for t in avail); share = {t: (1 - FLOOR) * w[t] / tot + FLOOR / len(avail) for t in avail}
            m = min(MINI, a.batch - len(batch)); k = spread(m, share, {t: len(rem[t]) for t in avail}, rng)
            for t, n in k.items():
                for _ in range(n):
                    i = draw(t); batch.append(i); alloc[t] += 1; g = POOL[i]["gold"]; y = np.zeros(3); y[g] = 1.0
                    cnt[t][0] += float(np.linalg.norm(np.exp(LN[i]) - y)); cnt[t][1] += 1          # output-layer gradient norm of the loss on this answer
                    if t in UNIT_TYPES:
                        for o in OPT[i]: PR[(t, o)][0] += float(-LN[i][g] + L0[i][g]); PR[(t, o)][1] += 1
        est = {t: round((cnt[t][0] + KAPPA * e_all) / (cnt[t][1] + KAPPA), 4) for t in TYPES}
        top = sorted(((ratio(t, o), t, o) for (t, o) in PR), reverse=True)
        est = dict(est, mean_ratio=round(float(np.mean([x[0] for x in top])) if top else 1.0, 3), labels_with_ratio_above_1=int(sum(x[0] > 1.0 for x in top)), largest_ratios=[dict(type=t, option=o, ratio=round(v, 2), tested=round(PR[(t, o)][1], 1)) for v, t, o in top[:12]])
    if a.arm in ("DEF", "DEFU", "ONE", "ANTI"):
        if a.arm != "ONE" or a.conf: cnt = {t: [DECAY * cnt[t][0], DECAY * cnt[t][1]] for t in TYPES}
        while len(batch) < a.batch:
            W, N = sum(c[0] for c in cnt.values()), sum(c[1] for c in cnt.values()); e_all = (W + 0.5) / (N + 1.0)
            e = {t: (cnt[t][0] + KAPPA * e_all) / (cnt[t][1] + KAPPA) for t in TYPES}; w = {t: (e[t] if a.arm != "ANTI" else 1 - e[t]) ** 2 for t in TYPES}
            avail = [t for t in TYPES if rem[t]]; tot = sum(w[t] for t in avail); share = {t: (1 - FLOOR) * w[t] / tot + FLOOR / len(avail) for t in avail}
            m = min(MINI, a.batch - len(batch)); k = spread(m, share, {t: len(rem[t]) for t in avail}, rng)
            for t, n in k.items():
                for _ in range(n):
                    i = draw(t) if a.arm == "DEFU" else rem[t].pop(); batch.append(i); alloc[t] += 1; g = POOL[i]["gold"]
                    if g != 2:
                        cnt[t][0] += fc[i] != g; cnt[t][1] += 1
                        if a.arm == "DEFU" and t in UNIT_TYPES:
                            for k in (0, 1): EV[(t, OPT[i][k])][0] += g == k; EV[(t, OPT[i][k])][1] += 1
        est = {t: round((cnt[t][0] + KAPPA * e_all) / (cnt[t][1] + KAPPA), 4) for t in TYPES}
    elif a.arm in ("BAL", "BALU"):
        have = collections.Counter(POOL[i]["meta"]["type"] for i in chosen)
        while len(batch) < a.batch:
            avail = [t for t in TYPES if rem[t]]; lo = min(have[t] for t in avail); c = [t for t in avail if have[t] == lo]; t = c[int(rng.integers(len(c)))]
            if a.arm == "BAL": batch.append(rem[t].pop())
            else:
                i = draw(t); batch.append(i); g = POOL[i]["gold"]
                if g != 2 and t in UNIT_TYPES:
                    for k in (0, 1): EV[(t, OPT[i][k])][0] += g == k; EV[(t, OPT[i][k])][1] += 1
            have[t] += 1; alloc[t] += 1
        est = {}
    elif a.arm == "PROP":
        allrem = [i for t in TYPES for i in rem[t]]; rng.shuffle(allrem); batch = allrem[:a.batch]; alloc = collections.Counter(POOL[i]["meta"]["type"] for i in batch); est = {}
    elif a.arm == "HARD":
        allrem = [i for t in TYPES for i in rem[t]]; rng.shuffle(allrem); wrong = [i for i in allrem if (fc[i] if POOL[i]["gold"] != 2 else th[i]) != POOL[i]["gold"]]
        ws = set(wrong); right = [i for i in allrem if i not in ws]; batch = (wrong + right)[:a.batch]; alloc = collections.Counter(POOL[i]["meta"]["type"] for i in batch); est = dict(wrong_in_pool=len(wrong))
    assert len(batch) == a.batch and len(set(batch)) == a.batch and not (set(batch) & taken)
    taken |= set(batch); chosen += batch
    if a.arm in ("DEFU", "BALU"):
        top = sorted(((gap2(t, o), t, o) for (t, o) in BEL), reverse=True)[:12]
        est = dict(est, model_wrong_in_batch_pct=round(100 * float(np.mean([fc[i] != POOL[i]["gold"] for i in batch if POOL[i]["gold"] != 2])), 1), largest_gaps=[dict(type=t, option=o, belief=round(BEL[(t, o)], 2), evidence=round((EV[(t, o)][0] + 0.5) / (EV[(t, o)][1] + 1.0), 2), released=int(EV[(t, o)][1])) for _, t, o in top])
    elif a.arm in ("DEF", "ONE", "ANTI"): est = dict(est, model_wrong_in_batch_pct=round(100 * float(np.mean([fc[i] != POOL[i]["gold"] for i in batch if POOL[i]["gold"] != 2])), 1))
    log.append(dict(round=r, answers_from=(src_name if a.arm in ("DEF", "DEFU", "BALU", "HBOS", "ONE", "ANTI", "HARD") else None), allocation={t: alloc[t] for t in TYPES}, estimated_error=est,
                    directional_in_batch=int(sum(POOL[i]["gold"] != 2 for i in batch)), cumulative={t: sum(POOL[i]["meta"]["type"] == t for i in chosen) for t in TYPES}))
    if not a.dry: json.dump(dict(arm=a.arm, seed=a.seed, mini=MINI, floor=FLOOR, kappa=KAPPA, decay=DECAY, rounds=log), open(H + f"out/{TAG}_sel.json", "w"), indent=1)
    print(f"round {r}: " + " ".join(f"{t}:{alloc[t]}" for t in TYPES if alloc[t]), flush=True)
    rows = train_rows(chosen); random.Random(seed_int("order", a.arm, a.seed, r)).shuffle(rows)
    fit_eval(r, rows, need_pool=(a.arm in ("DEF", "DEFU", "BALU", "HBOS", "ANTI", "HARD") and r < a.rounds))
print("done", TAG)
