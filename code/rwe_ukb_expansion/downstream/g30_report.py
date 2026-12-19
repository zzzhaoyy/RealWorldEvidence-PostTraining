#!/usr/bin/env python3
"""Deficit-guided evidence acquisition, step 3: report on the typed test of unseen entities (2026-12-12).
Primary score (fixed before the first run): MACRO forced choice = for each of the 27 rule-defined types, the share of test questions with a directional answer on
which the model's position-free choice between the two named options is the cohort's; the 27 shares are averaged with equal weight. Chance is 50 in every type.
Also given: the same by operator group, the worst five types, macro three-option accuracy (with the commonest answer of the type in the pool as reference), an
entity-blind rule fitted on ALL pool answers (the commonest winner among pool questions of the same type that name the same two options; 50 where it has none),
what each strategy asked for, and paired differences between arms with 95% intervals that resample the 26 clusters of test entities (a question counts with the
product of the multiplicities of its distinct clusters; seeds are averaged per question before resampling).
Added 2026-12-12 00:57, after round 1 showed that two training seeds of one arm differ by up to 5 points: (a) differences are taken over the seeds both arms
have; (b) a second interval ('+seeds') also resamples the seeds of each arm with replacement in every bootstrap draw, so it carries the seed-to-seed spread;
(c) '@mean' = the difference averaged over the rounds both arms have finished for those seeds (the whole budget curve, no round is picked); (d) the pairs
BALU-BAL, DEFU-DEF, DEFU-BAL for the two-level arms.
Usage: python g30_report.py  ->  out/g_report.json. Aggregates only."""
import json, os, glob, re, collections
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; T = json.load(open(H + "suite_gtest.json")); POOL = json.load(open(H + "suite_gpool.json")); TYPES = json.load(open(H + "out/g_types.json"))["types"]
ID = {x["id"]: i for i, x in enumerate(T)}; N = len(T); gold = np.array([x["gold"] for x in T]); typ = np.array([TYPES.index(x["meta"]["type"]) for x in T]); dirm = gold != 2
def clusters(m): cs = m["clusters"] if "clusters" in m else [m["cluster"]] + ([m["cluster_b"]] if "cluster_b" in m else []); return list(dict.fromkeys(str(c) for c in cs))
CL = sorted({c for x in T for c in clusters(x["meta"])}); CI = {c: k for k, c in enumerate(CL)}; ITEM_CL = [[CI[c] for c in clusters(x["meta"])] for x in T]
def load(name):
    d = json.load(open(H + f"out/{name}.json")); fc = np.zeros(N); th = np.zeros(N); seen = np.zeros(N, bool)
    for id_, s0 in zip(d["ids"], d["s0"]):
        i = ID[id_]; v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); fc[i] = float(int(v[:2].argmax()) == gold[i]); th[i] = float(int(v.argmax()) == gold[i]); seen[i] = True
    assert seen.all(), name; return fc, th
def macro(c, w=None, mask=dirm):
    w = np.ones(N) if w is None else w; out = []
    for t in range(len(TYPES)):
        m = mask & (typ == t); s = w[m].sum()
        if s > 0: out.append((w[m] * c[m]).sum() / s)
    return 100 * float(np.mean(out))
def by_type(c, mask=dirm): return {TYPES[t]: round(100 * float(c[mask & (typ == t)].mean()), 1) for t in range(len(TYPES))}
OPG = {"row|str": "one entity, stronger", "row|wk": "one entity, weaker", "col|str": "two entities, stronger", "col|wk": "two entities, weaker", "con|-": "effect modification", "sgn|-": "single effect"}
def by_group(c):
    bt = by_type(c); return {lab: round(float(np.mean([v for t, v in bt.items() if t.startswith(k)])), 1) for k, lab in OPG.items()}
rng = np.random.default_rng(20261212); BOOT = np.stack([np.bincount(rng.integers(len(CL), size=len(CL)), minlength=len(CL)) for _ in range(2000)])
_C1 = np.array([cs[0] for cs in ITEM_CL]); _C2 = np.array([cs[1] if len(cs) > 1 else -1 for cs in ITEM_CL]); assert max(len(cs) for cs in ITEM_CL) <= 2
def weights(b): b = np.asarray(b, float); return b[_C1] * np.where(_C2 >= 0, b[np.maximum(_C2, 0)], 1.0)   # product of the multiplicities of the item's distinct clusters
W = None
def diff_ci(c1, c2):
    global W
    if W is None: W = [weights(b) for b in BOOT]
    d = [macro(c1, w) - macro(c2, w) for w in W]; lo, hi = np.percentile(d, [2.5, 97.5]); return [round(macro(c1) - macro(c2), 1), round(float(lo), 1), round(float(hi), 1)]
# references
def opts(x): L = x["messages"][1]["content"].split("\n\nOptions:\n", 1)[1].split("\n\n")[0].split("\n"); return [L[0][3:], L[1][3:]]
win = collections.defaultdict(collections.Counter); com = collections.defaultdict(collections.Counter)
for x in POOL:
    o = opts(x); com[x["meta"]["type"]][2 if x["gold"] == 2 else 0] += 1
    if x["gold"] != 2: win[(x["meta"]["type"], frozenset(o))][o[x["gold"]]] += 1
rule = np.full(N, 0.5)
for i, x in enumerate(T):
    if gold[i] == 2: continue
    o = opts(x); c = win.get((x["meta"]["type"], frozenset(o)))
    if c and c[o[0]] != c[o[1]]: rule[i] = float((0 if c[o[0]] > c[o[1]] else 1) == gold[i])
none_ref = np.array([float((gold[i] == 2) == (com[x["meta"]["type"]][2] > com[x["meta"]["type"]][0])) if True else 0 for i, x in enumerate(T)])  # 'none' when it is the commoner class of the type in the pool; a directional guess then counts as wrong, a 'none' guess on directional truth as wrong
R = dict(n_test=N, n_types=len(TYPES), n_clusters=len(CL), directional=int(dirm.sum()))
bfc, bth = load("g_test_base"); R["untrained"] = dict(macro_fc=round(macro(bfc), 1), macro_three=round(macro(bth, mask=np.ones(N, bool)), 1), groups=by_group(bfc), types=by_type(bfc))
R["entity_blind_rule_all_pool"] = dict(macro_fc=round(macro(rule), 1), groups=by_group(rule), types=by_type(rule))
runs = collections.defaultdict(dict)
for f in sorted(glob.glob(H + "out/g_*_s*_r*_test.json")):
    m = re.match(r"g_([A-Z]+)_s(\d+)_r(\d+)_test", os.path.basename(f)); runs[(m.group(1), int(m.group(3)))][int(m.group(2))] = load(os.path.basename(f)[:-5])
ARMS = sorted({k[0] for k in runs}); R["arms"] = {}; MEAN = {}
for (arm, r), sd in sorted(runs.items()):
    fc = np.mean([v[0] for v in sd.values()], 0); th = np.mean([v[1] for v in sd.values()], 0); MEAN[(arm, r)] = fc
    R["arms"].setdefault(arm, {})[str(r)] = dict(seeds=sorted(sd), macro_fc=round(macro(fc), 1), macro_fc_by_seed={str(s): round(macro(v[0]), 1) for s, v in sorted(sd.items())},
        macro_three=round(macro(th, mask=np.ones(N, bool)), 1), groups=by_group(fc), worst5=round(float(np.mean(sorted(by_type(fc).values())[:5])), 1), types=by_type(fc), gain_over_untrained=diff_ci(fc, bfc))
# per run: point macro and the macro under every bootstrap draw of the test clusters (the macro is linear in the per-question score, so seeds can be averaged afterwards)
TM = np.stack([(dirm & (typ == t)).astype(np.float32) for t in range(len(TYPES))]); WB = np.stack([weights(b) for b in BOOT]).astype(np.float32); DEN = WB @ TM.T; ok = DEN > 0
def boot_macro(c): num = (WB * c.astype(np.float32)) @ TM.T; return 100 * np.where(ok, num / np.where(ok, DEN, 1), np.nan)   # draws x types
BM = {(arm, r, sd_): np.nanmean(boot_macro(v[0]), 1) for (arm, r), d in runs.items() for sd_, v in d.items()}; PM = {(arm, r, sd_): macro(v[0]) for (arm, r), d in runs.items() for sd_, v in d.items()}
srng = np.random.default_rng(20261213)
def pair(a1, a2, rounds):
    """difference a1 - a2 over the seeds both have in ALL the given rounds: point, cluster interval, cluster + seed interval"""
    s1 = sorted(set.intersection(*[set(runs[(a1, r)]) for r in rounds])); s2 = sorted(set.intersection(*[set(runs[(a2, r)]) for r in rounds]))
    if a2 == "DEFPERM" or a1 == "DEFPERM": s1 = s2 = sorted(set(s1) & set(s2))
    if not s1 or not s2: return None
    def avg(arm, seeds, X): return np.mean([np.mean([X[(arm, r, q)] for q in seeds], 0) for r in rounds], 0)
    pt = float(avg(a1, s1, PM) - avg(a2, s2, PM)); d = avg(a1, s1, BM) - avg(a2, s2, BM); lo, hi = np.percentile(d, [2.5, 97.5])
    d2 = np.empty(len(BOOT))
    for b in range(len(BOOT)):
        q1 = srng.choice(s1, len(s1)); q2 = srng.choice(s2, len(s2)); d2[b] = np.mean([np.mean([BM[(a1, r, q)][b] for q in q1]) - np.mean([BM[(a2, r, q)][b] for q in q2]) for r in rounds])
    lo2, hi2 = np.percentile(d2, [2.5, 97.5])
    return dict(diff=round(pt, 1), ci_clusters=[round(float(lo), 1), round(float(hi), 1)], ci_clusters_seeds=[round(float(lo2), 1), round(float(hi2), 1)], seeds=[s1, s2], rounds=list(rounds),
                by_seed=[[round(float(np.mean([PM[(a1, r, q)] for r in rounds])), 1) for q in s1], [round(float(np.mean([PM[(a2, r, q)] for r in rounds])), 1) for q in s2]])
PAIRS = (("DEF", "BAL"), ("DEF", "PROP"), ("BAL", "PROP"), ("DEF", "ONE"), ("DEF", "ANTI"), ("DEF", "HARD"), ("DEF", "DEFPERM"), ("BALU", "BAL"), ("DEFU", "DEF"), ("DEFU", "BAL"), ("BALU", "PROP"), ("HBOS", "BAL"), ("HBOS", "DEF"), ("HBOS", "DEFU"))
R["differences"] = {}; RS = sorted({k[1] for k in MEAN})
for a1, a2 in PAIRS:
    for r in RS:
        if (a1, r) in runs and (a2, r) in runs:
            v = pair(a1, a2, [r])
            if v: R["differences"][f"{a1}-{a2}@r{r}"] = v
    both = [r for r in RS if (a1, r) in runs and (a2, r) in runs]; 
    while len(both) > 1 and pair(a1, a2, both) is None: both = both[:-1]
    if len(both) > 1 and a2 != "DEFPERM":
        v = pair(a1, a2, both)
        if v: R["differences"][f"{a1}-{a2}@mean"] = v
R["asked"] = {}
for f in sorted(glob.glob(H + "out/g_*_s*_sel.json")):
    d = json.load(open(f))
    if "rounds" not in d: continue
    cum = d["rounds"][-1]["cumulative"]; tot = sum(cum.values())
    R["asked"][os.path.basename(f)[2:-9]] = dict(rounds=len(d["rounds"]), by_group={lab: round(100 * sum(v for t, v in cum.items() if t.startswith(k)) / tot, 1) for k, lab in OPG.items()},
        directional_pct=round(100 * sum(x["directional_in_batch"] for x in d["rounds"]) / tot, 1), per_round_by_group=[{k: sum(v for t, v in x["allocation"].items() if t.startswith(k)) for k in OPG} for x in d["rounds"]])
json.dump(R, open(H + "out/g_report.json", "w"), indent=1)
print(f"test {N} questions, {len(TYPES)} types, {len(CL)} clusters | untrained macro forced choice {R['untrained']['macro_fc']} | entity-blind rule (all pool answers) {R['entity_blind_rule_all_pool']['macro_fc']}")
print("untrained by group:", R["untrained"]["groups"]); print("rule by group:     ", R["entity_blind_rule_all_pool"]["groups"])
print(f"\n{'arm':9s}" + "".join(f"{'r' + str(r):>26s}" for r in sorted({k[1] for k in MEAN})))
for arm in ARMS:
    print(f"{arm:9s}" + "".join((f"{R['arms'][arm][str(r)]['macro_fc']:8.1f} " + str(list(R['arms'][arm][str(r)]['macro_fc_by_seed'].values())) + f" w5 {R['arms'][arm][str(r)]['worst5']:.1f}").rjust(26) if str(r) in R["arms"][arm] else " " * 26 for r in sorted({k[1] for k in MEAN})))
for arm in ARMS:
    last = max(R["arms"][arm], key=int); print(f"  {arm} r{last} groups:", R["arms"][arm][last]["groups"], "| three-option", R["arms"][arm][last]["macro_three"])
print("\ndifferences (macro forced choice; 95% intervals resampling test clusters, and test clusters + training seeds):")
for k, v in R["differences"].items(): print(f"  {k:18s} {v['diff']:+5.1f}  clusters [{v['ci_clusters'][0]:+.1f}, {v['ci_clusters'][1]:+.1f}]  +seeds [{v['ci_clusters_seeds'][0]:+.1f}, {v['ci_clusters_seeds'][1]:+.1f}]  seeds {v['seeds'][0]} vs {v['seeds'][1]}  rounds {v['rounds']}  by seed {v['by_seed'][0]} vs {v['by_seed'][1]}")
print("\nasked for (share of released answers by operator group, %):")
for k, v in R["asked"].items(): print(f"  {k:12s} {v['by_group']} | directional {v['directional_pct']}%")
