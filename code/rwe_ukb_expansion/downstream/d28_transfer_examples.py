#!/usr/bin/env python3
"""What moves from one question family to another (2026-12-03): the case 'trained only on C2B (condition -> biomarker level), tested on C2D (condition -> later new
diagnosis) and B2C (biomarker -> later new diagnosis)'. Entities of the test questions were never trained on; the C2B-only models never practised a C2D or B2C question.
Part A  accuracy (forced choice between the two directions) of the untrained model, the C2B-only models and the own-family models, split by whether the entity-blind
        target rule of the TEST family is right; share of first-option answers (position); pair-balanced accuracy and contrast pairs (blind = 50 / 0).
Part B  which targets are chosen: per target of the test family, how often it is chosen when offered, against how often it is the right answer.
Part C  structure of the cohort that could carry the transfer, no model involved: do the C2B table and the B2C table give the same answer for the same condition and
        the same two biomarkers? how well does the C2B target rule answer B2C questions? how many directional questions does each single-family training set hold?
Part D  examples drawn by rule (seed 0): C2D contrast pairs and B2C questions that are wrong for the untrained model and right for all three C2B-only models, and one
        of the reverse kind; with the cohort's numbers and what the C2B-only model had practised.
Aggregates and question text only. Usage: python d28_transfer_examples.py -> out/transfer_examples.json"""
import json, os, sys, random, collections, itertools
import numpy as np
import d25_within_pair as P
H = P.H; D = "/path/to/workspace/CVD_ModelBased/discovery/"
SRC = {}
for f in ("out/rl/judge_questions.json", "out/rl/judge_questions_x.json"):
    for q in json.load(open(D + f)): SRC[q["qid"]] = q
T2 = json.load(open(D + "out/rl/table2.json")); _t = collections.defaultdict(list)
for p, v in T2.items():
    if v["split"] == "train":
        for c in v["cands"]: _t[(c["fam"], c["target"])].append(abs(c["d"]))
TYP = {k: float(np.median(v)) for k, v in _t.items()}
S = [x for x in P.S if x["set"] in ("ukb_test_within", "ukb_test_cross") and x["gold"] != 2]
R3 = lambda a: [a, a + "_r1", a + "_r2"]; ARMS = {"untrained": ["base"], "C2B only": R3("div_K1_C2B"), "C2D only": R3("div_K1_C2D"), "B2C only": R3("div_K1_B2C")}
def fcd(run): d = json.load(open(H + f"out/{run}.json")); return {i: int(np.argmax(s[:2])) for i, s in zip(d["ids"], d["s0"])}
FC = {n: [fcd(r) for r in runs] for n, runs in ARMS.items()}
def src(x): return SRC[x["id"].split("|", 3)[3]]
def rule(x, fam=None):
    m = x["meta"]; a, b = TYP.get((fam or m["family"], m["a"])), TYP.get((fam or m["family"], m["b"])); return None if a is None or b is None or a == b else (0 if a > b else 1)
J = {}; lines = []
def L(s=""): print(s, flush=True); lines.append(s)
def acc(n, Q): return 100 * float(np.mean([[r[x["id"]] == x["gold"] for x in Q] for r in FC[n]])) if Q else float("nan")
L("A. Forced choice on directional test questions (entities never trained on), mean of the runs")
for fam in ("C2D", "B2C", "C2B"):
    for form, st in (("row", "ukb_test_within"), ("col", "ukb_test_cross")):
        Q = [x for x in S if x["set"] == st and x["meta"]["family"] == fam]; own = fam + " only"; row = f"   {fam} {form} ({len(Q):4d} q): " + "  ".join(f"{n} {acc(n, Q):5.1f}" for n in ARMS)
        if form == "row":
            rr = [x for x in Q if rule(x) is not None and rule(x) == x["gold"]]; rw = [x for x in Q if rule(x) is not None and rule(x) != x["gold"]]
            row += f"\n        target rule of {fam}: {100 * len(rr) / (len(rr) + len(rw)):.1f}; where the rule is right ({len(rr)}): " + "  ".join(f"{n} {acc(n, rr):5.1f}" for n in ARMS) + f"\n        where the rule is wrong ({len(rw)}): " + "  ".join(f"{n} {acc(n, rw):5.1f}" for n in ARMS)
            row += "\n        answers the first option (%): gold " + f"{100 * np.mean([x['gold'] == 0 for x in Q]):.1f}  " + "  ".join(f"{n} {100 * float(np.mean([[r[x['id']] == 0 for x in Q] for r in FC[n]])):5.1f}" for n in ARMS)
            J[f"A|{fam}|row"] = dict(n=len(Q), rule=100 * len(rr) / (len(rr) + len(rw)), n_rule_right=len(rr), n_rule_wrong=len(rw), **{n: dict(all=acc(n, Q), rule_right=acc(n, rr), rule_wrong=acc(n, rw)) for n in ARMS})
        else: J[f"A|{fam}|col"] = dict(n=len(Q), **{n: dict(all=acc(n, Q)) for n in ARMS})
        L(row)
L("\n   Pair-balanced accuracy (any entity-blind / target-blind answer = 50) and contrast pairs with both answers right (blind = 0, coin = 25), per family")
def pairs(co, fam): d = P.DATA[co]; return {k: g for k, g in d["G"].items() if k[0] == fam}
def vv(n, co): Q = P.DATA[co]["Q"]; return np.mean([[float(r[x["id"]] == x["gold"]) for x in Q] for r in FC[n]], 0)
def both_all(n, co, G):                                   # share of contrast pairs right in EVERY run of the arm
    Q = P.DATA[co]["Q"]; ok = np.all([[r[x["id"]] == x["gold"] for x in Q] for r in FC[n]], 0); num = den = 0
    for a, b in G.values():
        for i, j in itertools.product(a, b): num += bool(ok[i] and ok[j]); den += 1
    return 100 * num / den if den else float("nan"), den
for fam in ("C2D", "B2C", "C2B"):
    for co in ("UKB one-entity", "UKB two-entity"):
        G = pairs(co, fam)
        if not G: continue
        nq = sum(len(a) + len(b) for a, b in G.values()); out = {n: (P.bal(vv(n, co), G), both_all(n, co, G)[0]) for n in ARMS}; npair = both_all("untrained", co, G)[1]
        J[f"A|pairs|{fam}|{co}"] = dict(groups=len(G), questions=nq, contrast_pairs=npair, **{n: dict(balanced=v[0], both_all_runs=v[1]) for n, v in out.items()})
        L(f"   {fam} {co}: {len(G)} groups, {nq} q, {npair} contrast pairs | balanced: " + "  ".join(f"{n} {v[0]:5.1f}" for n, v in out.items()) + " | both right in every run: " + "  ".join(f"{n} {v[1]:5.1f}" for n, v in out.items()))
L("\nB. Which target is chosen (row form): share of the questions offering a target in which it is chosen, against the share in which it is the right answer")
for fam in ("C2D", "B2C"):
    Q = [x for x in S if x["set"] == "ukb_test_within" and x["meta"]["family"] == fam]; off = collections.Counter(); win = collections.Counter(); ch = {n: collections.Counter() for n in ARMS}
    for x in Q:
        m = x["meta"]; o = [m["a"], m["b"]]
        for t in o: off[t] += 1
        win[o[x["gold"]]] += 1
        for n in ARMS:
            for r in FC[n]: ch[n][o[r[x["id"]]]] += 1 / len(FC[n])
    T = [t for t in off if off[t] >= 15]; tw = np.array([win[t] / off[t] for t in T]); J[f"B|{fam}"] = dict(targets=len(T))
    L(f"   {fam}: {len(T)} targets offered at least 15 times. Mean absolute gap between 'chosen' and 'right' share (points), and correlation across targets:")
    for n in ARMS:
        c = np.array([ch[n][t] / off[t] for t in T]); J[f"B|{fam}"][n] = dict(gap=100 * float(np.mean(np.abs(c - tw))), corr=float(np.corrcoef(c, tw)[0, 1])); L(f"      {n:10s} gap {100 * np.mean(np.abs(c - tw)):5.1f}   corr {np.corrcoef(c, tw)[0, 1]:+.2f}")
    d0 = sorted(T, key=lambda t: -(ch["untrained"][t] / off[t] - win[t] / off[t])); J[f"B|{fam}"]["over"] = [dict(target=t, offered=off[t], right=100 * win[t] / off[t], **{n: 100 * ch[n][t] / off[t] for n in ARMS}) for t in d0[:4] + d0[-4:]]
    L("      most over-chosen by the untrained model (top 4) and most under-chosen (bottom 4):   target (offered): right | " + " / ".join(ARMS))
    for e in J[f"B|{fam}"]["over"]: L(f"         {e['target']:28s} ({e['offered']:3d}): {e['right']:5.1f} | " + " / ".join(f"{e[n]:5.1f}" for n in ARMS))
L("\nC. Structure of the cohort (no model): the same condition and the same two biomarkers in the C2B table and in the B2C table")
W = [q for q in SRC.values() if "pid_b" not in q and q["fam"] in ("C2B", "B2C")]; byk = collections.defaultdict(dict)
for q in W: byk[(q["pid"], frozenset((q["a"], q["b"])))][q["fam"]] = q
def winner(q): return "none" if q["gold"] == 2 else [q["a"], q["b"]][q["gold"]]
both = [(k, v) for k, v in byk.items() if len(v) == 2]; dd = [(k, v) for k, v in both if v["C2B"]["gold"] != 2 and v["B2C"]["gold"] != 2]
same = sum(winner(v["C2B"]) == winner(v["B2C"]) for k, v in dd); J["C|agree"] = dict(both=len(both), both_directional=len(dd), same=same)
L(f"   questions about the same (condition, biomarker pair) in both tables: {len(both)}; both with a direction: {len(dd)}; same biomarker wins in {same} ({100 * same / max(1, len(dd)):.1f}%)")
cnt = collections.Counter((winner(v["C2B"]) != "none", winner(v["B2C"]) != "none") for k, v in both); J["C|cross"] = {f"{a}|{b}": n for (a, b), n in cnt.items()}
L(f"   C2B has a direction / B2C has a direction: yes-yes {cnt[(True, True)]}, yes-no {cnt[(True, False)]}, no-yes {cnt[(False, True)]}, no-no {cnt[(False, False)]}")
Qb = [x for x in S if x["set"] == "ukb_test_within" and x["meta"]["family"] == "B2C"]; r = [(rule(x, "C2B"), x["gold"]) for x in Qb]; r = [(a, g) for a, g in r if a is not None]
J["C|c2b_rule_on_b2c"] = dict(n=len(r), acc=100 * float(np.mean([a == g for a, g in r])) if r else None); L(f"   the C2B target rule (larger typical |difference| of the biomarker in the C2B table) applied to the {len(r)} B2C test questions: {J['C|c2b_rule_on_b2c']['acc']:.1f}% right (the B2C rule itself: {J['A|B2C|row']['rule']:.1f})")
Qc = [x for x in S if x["set"] == "ukb_test_within" and x["meta"]["family"] == "C2B"]; r = [(rule(x, "B2C"), x["gold"]) for x in Qc]; r = [(a, g) for a, g in r if a is not None]
J["C|b2c_rule_on_c2b"] = dict(n=len(r), acc=100 * float(np.mean([a == g for a, g in r])) if r else None); L(f"   the B2C target rule applied to the {len(r)} C2B test questions: {J['C|b2c_rule_on_c2b']['acc']:.1f}% right (the C2B rule itself: {J['A|C2B|row']['rule']:.1f})")
L("   directional questions in each single-family training set (of 1,800: 600 row + 1,200 col)")
for f in ("C2D", "C2B", "B2C"):
    tr = json.load(open(H + f"train/K1_{f}.json")); g = collections.Counter((t["form"], t["gold"] != 2) for t in tr); J[f"C|train|{f}"] = dict(row_dir=g[("within", True)], row_none=g[("within", False)], col_dir=g[("cross", True)], col_none=g[("cross", False)])
    L(f"      {f} only: row {g[('within', True)]} directional / {g[('within', False)]} no difference; col {g[('cross', True)]} / {g[('cross', False)]}")
# ---- position check: the forced choice above reads the scores of the ORIGINAL option order only; the three-option answer 'pred' combines both orders
def p3(run): d = json.load(open(H + f"out/{run}.json")); return dict(zip(d["ids"], d["pred"]))
P3 = {n: [p3(r) for r in runs] for n, runs in ARMS.items()}
L("\n   Position check: three-option answer that combines both option orders, same directional questions ('no clear difference' counts as wrong)")
for fam in ("C2D", "B2C"):
    Q = [x for x in S if x["set"] == "ukb_test_within" and x["meta"]["family"] == fam]; v = {n: 100 * float(np.mean([[r[x["id"]] == x["gold"] for x in Q] for r in P3[n]])) for n in ARMS}; nn = {n: 100 * float(np.mean([[r[x["id"]] == 2 for x in Q] for r in P3[n]])) for n in ARMS}
    J[f"A|three|{fam}|row"] = dict(acc=v, says_none=nn); L(f"   {fam} row: " + "  ".join(f"{n} {v[n]:5.1f}" for n in ARMS) + "   | answers 'no clear difference': " + "  ".join(f"{n} {nn[n]:4.1f}" for n in ARMS))
# ---- D. examples by rule
TRB = [SRC[t["qid"]] for t in json.load(open(H + "train/K1_C2B.json")) if t["form"] == "within"]
def letters(x, n): o = src(x)["options"]; return [o[r[x["id"]]] for r in FC[n]]
def show(x):
    s = src(x); o = s["options"]; e = dict(id=x["id"], family=s["fam"], subject=s["pid"].split("_", 1)[1], question=s["question"], options=o, gold=o[x["gold"]], gold_index=int(x["gold"]), eff=s["eff"], answers={n: letters(x, n) for n in ("untrained", "C2B only", x["meta"]["family"] + " only")},
                                    answer_index={n: [int(r[x["id"]]) for r in FC[n]] for n in ("untrained", "C2B only", x["meta"]["family"] + " only")})
    L(f"      Q: {s['question']}\n         options: {o[0]} | {o[1]}      cohort (pooled held-out estimates): {o[0]} {s['eff'][0]:+.3f}, {o[1]} {s['eff'][1]:+.3f}  ->  answer: {o[x['gold']]}")
    L("         " + "; ".join(f"{n}: {' / '.join(v)}" for n, v in e["answers"].items())); return e
L("\nD. Examples by rule (seed 0; 'after' = right in all three C2B-only runs)")
co = "UKB one-entity"; Q = P.DATA[co]["Q"]; G = pairs(co, "C2D"); okb = np.array([FC["untrained"][0][x["id"]] == x["gold"] for x in Q]); oka = np.all([[r[x["id"]] == x["gold"] for x in Q] for r in FC["C2B only"]], 0); pool = collections.defaultdict(list)
for k in sorted(G, key=str):
    a, b = G[k]
    for i, j in itertools.product(a, b):
        bf, af = bool(okb[i] and okb[j]), bool(oka[i] and oka[j]); pool["kept" if bf and af else "gained" if af else "lost" if bf else "never"].append((int(i), int(j)))
J["D|C2D"] = dict(pools={k: len(v) for k, v in pool.items()}, examples=[]); L(f"   C2D contrast pairs (one entity, two later diagnoses; {sum(len(v) for v in pool.values())} pairs): gained {len(pool['gained'])}, lost {len(pool['lost'])}, both right before and after {len(pool['kept'])}, not both right after {len(pool['never'])}")
for tag, n in (("gained", 3), ("lost", 1)):
    pl = list(pool[tag]); random.Random(0).shuffle(pl); seen = set()
    for i, j in pl:
        key = frozenset((Q[i]["meta"]["a"], Q[i]["meta"]["b"]))
        if key in seen: continue
        seen.add(key); L(f"    - [{tag}]"); J["D|C2D"]["examples"].append(dict(pool=tag, questions=[show(Q[i]), show(Q[j])]))
        if len(seen) >= n: break
Qb = [x for x in S if x["set"] == "ukb_test_within" and x["meta"]["family"] == "B2C"]; g = [x for x in Qb if FC["untrained"][0][x["id"]] != x["gold"] and all(r[x["id"]] == x["gold"] for r in FC["C2B only"])]; lo = [x for x in Qb if FC["untrained"][0][x["id"]] == x["gold"] and not all(r[x["id"]] == x["gold"] for r in FC["C2B only"])]
kp = sum(FC["untrained"][0][x["id"]] == x["gold"] and all(r[x["id"]] == x["gold"] for r in FC["C2B only"]) for x in Qb)
J["D|B2C"] = dict(pools=dict(questions=len(Qb), gained=len(g), lost=len(lo), kept=int(kp)), examples=[]); L(f"   B2C questions (one condition, two baseline biomarkers; {len(Qb)} directional): wrong -> right {len(g)}, right -> not right {len(lo)}, right before and after {kp}")
def practised(x):
    m = x["meta"]; out = collections.defaultdict(list)
    for q in TRB:
        if {q["a"], q["b"]} == {m["a"], m["b"]}: out[winner(q)].append(q["pid"].split("_", 1)[1])
    return {k: sorted(v) for k, v in out.items()}
def twin(x):
    """the cohort's own C2B answer for the SAME test condition and the same two biomarkers (never trained on): shows that the two tables agree"""
    m = x["meta"]; v = byk.get((m["pid"], frozenset((m["a"], m["b"]))), {}).get("C2B"); return None if v is None else dict(options=[v["a"], v["b"]], eff=v["eff"], answer=winner(v))
for tag, pl, n in (("gained", g, 3), ("lost", lo, 1)):
    pl = list(pl); random.Random(0).shuffle(pl); seen = set()
    for x in pl:
        key = frozenset((x["meta"]["a"], x["meta"]["b"]))
        if key in seen: continue
        seen.add(key); L(f"    - [{tag}]"); e = show(x); e["pool"] = tag; e["practised_c2b_same_biomarkers"] = practised(x); e["c2b_same_condition"] = twin(x); J["D|B2C"]["examples"].append(e)
        L("         practised (C2B training questions with the same two biomarkers, other conditions): " + ("; ".join(f"{len(v)} answer '{t}' ({', '.join(v[:5])}{' ...' if len(v) > 5 else ''})" for t, v in sorted(e["practised_c2b_same_biomarkers"].items(), key=lambda kv: -len(kv[1]))) or "none"))
        t = e["c2b_same_condition"]; L("         the cohort's C2B answer for this same condition (not trained on): " + (f"{t['options'][0]} {t['eff'][0]:+.3f}, {t['options'][1]} {t['eff'][1]:+.3f} -> {t['answer']}" if t else "no such question"))
        if len(seen) >= n: break
open(H + "out/transfer_examples.txt", "w").write("\n".join(lines) + "\n"); json.dump(J, open(H + "out/transfer_examples.json", "w"), indent=1)
