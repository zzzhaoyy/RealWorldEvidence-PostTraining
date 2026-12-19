#!/usr/bin/env python3
"""KG bridge — the report. CPU only; reads saved predictions (out/kgx/pred_*.json). Every number is on entities that never appear in training (not as the entity, not as an option, not as a target).
Sections: 1 accuracy  2 paired contrasts  3 kinds of error (real differences found / missed / wrong side; false alarms)  4 what changed from before to after
          5 misled by related training entities?  6 near-twin entities  7 a domain never trained on  8 where the graph helps
Intervals: clusters of related entities resampled 2,000 times (for questions with two entities, a question counts with the product of the multiplicities of its two clusters).
Usage: python kgx/k50_report.py [split=test]  ->  screen + out/kgx/report_<split>.json"""
import sys, os, json, collections, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import kgenv as K
split = sys.argv[1] if len(sys.argv) > 1 else "test"; SIM = json.load(open(K.OUT + "entity_sim.json")); T2 = K.T2; R = {}
ARMS = [("commonest answer", "mf_commonest", "mf"), ("target statistics only", "mf_blind", "mf"), ("graph features, no LLM", "mf_kgfeat", "mf"), ("graph-similarity transfer, no LLM", "mf_kgkernel", "mf"),
        ("untrained", "base", "none"), ("untrained + graph", "base", "kg"), ("trained", "sft_none", "none"), ("trained + graph", "sft_kg", "kg"),
        ("trained with graph, graph removed at test", "sft_kg", "none"), ("trained with graph, shuffled graph at test", "sft_kg", "shuffle"), ("trained without graph, graph added at test", "sft_none", "kg"), ("trained + shuffled graph", "sft_shuf", "shuffle"),
        ("trained on disease only", "dis_none", "none"), ("trained on disease only + graph", "dis_kg", "kg"), ("trained on genetics/drug only", "gen_none", "none"), ("trained on genetics/drug only + graph", "gen_kg", "kg")]
class Set:
    def __init__(self, form):
        self.form = form; self.qs = qs = K.questions(form, split); self.g = np.array([q["gold"] for q in qs]); self.dom = np.array([K.DOMAIN[q["fam"]] for q in qs]); self.fam = np.array([q["fam"] for q in qs]); self.P = {}
        for lab, nm, kg in ARMS:
            f = K.OUT + f"pred_{nm}__{kg}__{form}__{split}.json"
            if os.path.exists(f): d = json.load(open(f)); assert d["qids"] == [q["qid"] for q in qs], f; self.P[lab] = np.array(d["pred"])
        ca = np.array([q["cluster"] for q in qs]); cb = np.array([q.get("cluster_b", q["cluster"]) for q in qs]); keys = sorted(set(ca) | set(cb)); ki = {c: i for i, c in enumerate(keys)}; ia = np.array([ki[c] for c in ca]); ib = np.array([ki[c] for c in cb]); rng = np.random.default_rng(0); self.W = []
        for _ in range(2000): m = np.bincount(rng.integers(0, len(keys), len(keys)), minlength=len(keys)); self.W.append(np.where(ia == ib, m[ia], m[ia] * m[ib]).astype(float))
        self.W = np.array(self.W); self.twin = (ca == cb) if form == "cross" else np.zeros(len(qs), bool)
        self.maxsim = np.array([max([max([s for p2, s in SIM.get(p, {}).items() if T2[p2]["split"] == "train"] or [0.0]) for p in ({q["pid"], q.get("pid_b", q["pid"])})]) for q in qs])
    def ok(self, lab): return (self.P[lab] == self.g).astype(float)
    def ci(self, v, mask=None):
        m = np.ones(len(v), bool) if mask is None else mask
        if m.sum() == 0: return (float("nan"),) * 3
        w = self.W[:, m]; b = (w * v[m]).sum(1) / np.maximum(w.sum(1), 1e-9); return 100 * v[m].mean(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)
S = {f: Set(f) for f in ("within", "cross")}; NAMES = {"within": "one entity, two targets", "cross": "one target, two entities"}
def fmt(t, sign=False): return "   n/a" if np.isnan(t[0]) else (f"{t[0]:+5.1f} [{t[1]:+.1f}, {t[2]:+.1f}]" if sign else f"{t[0]:5.1f} [{t[1]:.1f}, {t[2]:.1f}]")
print(f"KG BRIDGE REPORT — {split} split; training set: {len(K.train_set())} questions about {len({q['pid'] for q in K.train_set()} | {q.get('pid_b', q['pid']) for q in K.train_set()})} entities; no evaluation entity is named in training")
# ---------------------------------------------------------------- 1 accuracy
print("\n1. ACCURACY (%) on unseen entities")
for f, s in S.items():
    ents = {q["pid"] for q in s.qs} | {q.get("pid_b", q["pid"]) for q in s.qs}; print(f"\n  [{NAMES[f]}]  {len(s.qs)} questions, {len(ents)} entities | truth: named option {100 * (s.g != 2).mean():.1f}%, 'no clear difference' {100 * (s.g == 2).mean():.1f}% | by domain: " + ", ".join(f"{d} {int((s.dom == d).sum())}" for d in ("disease", "genetics", "drug")))
    print(f"  {'arm':44s} {'all':>19s} {'disease':>8s} {'genetics':>8s} {'drug':>6s}"); R.setdefault("accuracy", {})[f] = {}
    for lab in s.P:
        v = s.ok(lab); a = s.ci(v); R["accuracy"][f][lab] = dict(all=a, **{d: 100 * v[s.dom == d].mean() for d in ("disease", "genetics", "drug")}); print(f"  {lab:44s} {fmt(a):>19s} {100 * v[s.dom == 'disease'].mean():8.1f} {100 * v[s.dom == 'genetics'].mean():8.1f} {100 * v[s.dom == 'drug'].mean():6.1f}")
# ---------------------------------------------------------------- 2 contrasts
CON = [("training on verified evidence (no graph)", "trained", "untrained"), ("graph alone, no training", "untrained + graph", "untrained"), ("graph on top of training", "trained + graph", "trained"), ("training on top of the graph", "trained + graph", "untrained + graph"),
       ("both together", "trained + graph", "untrained"), ("true graph vs shuffled graph (trained each way)", "trained + graph", "trained + shuffled graph"), ("true graph vs shuffled at test only", "trained + graph", "trained with graph, shuffled graph at test"),
       ("trained+graph vs graph features without LLM", "trained + graph", "graph features, no LLM"), ("trained vs target statistics", "trained", "target statistics only")]
print("\n2. PAIRED CONTRASTS (percentage points, same questions)"); R["contrasts"] = {}
for f, s in S.items():
    print(f"\n  [{NAMES[f]}]  {'contrast':52s} {'all':>20s} {'disease':>20s} {'genetics':>20s} {'drug':>20s}"); R["contrasts"][f] = {}
    for nm, a, b in CON:
        if a in s.P and b in s.P:
            d = s.ok(a) - s.ok(b); row = [s.ci(d)] + [s.ci(d, s.dom == x) for x in ("disease", "genetics", "drug")]; R["contrasts"][f][nm] = row; print(f"  {'':27s}{nm:52s} " + " ".join(f"{fmt(t, True):>20s}" for t in row))
# ---------------------------------------------------------------- 3 kinds of error
print("\n3. KINDS OF ERROR.  When the truth is a real difference: found (right option) / MISSED (answered 'no clear difference' = false negative) / wrong side.  When the truth is 'no clear difference': right / FALSE ALARM (named an option).")
print("   'precision' = of all the times the model named an option, how often that option was right.")
MAIN = ["untrained", "untrained + graph", "trained", "trained + graph", "trained + shuffled graph", "target statistics only", "graph features, no LLM"]; R["errors"] = {}
for f, s in S.items():
    d = s.g != 2; z = ~d; print(f"\n  [{NAMES[f]}]  real difference n={d.sum()}, no difference n={z.sum()}\n  {'arm':30s} {'found':>7s} {'MISSED':>7s} {'wrong':>7s} | {'right':>7s} {'F.ALARM':>7s} | {'precision':>9s} {'names an option':>15s}"); R["errors"][f] = {}
    for lab in MAIN:
        if lab not in s.P: continue
        p = s.P[lab]; tp = (p[d] == s.g[d]).mean(); fn = (p[d] == 2).mean(); ws = 1 - tp - fn; tn = (p[z] == 2).mean(); fa = 1 - tn; named = p != 2; prec = (p[named] == s.g[named]).mean() if named.any() else float("nan")
        R["errors"][f][lab] = dict(found=100 * tp, missed=100 * fn, wrong_side=100 * ws, right_null=100 * tn, false_alarm=100 * fa, precision=100 * prec, names=100 * named.mean()); print(f"  {lab:30s} {100 * tp:7.1f} {100 * fn:7.1f} {100 * ws:7.1f} | {100 * tn:7.1f} {100 * fa:7.1f} | {100 * prec:9.1f} {100 * named.mean():15.1f}")
# ---------------------------------------------------------------- 4 before -> after
print("\n4. WHAT CHANGED, question by question (% of all questions).  fixed = wrong before, right after; BROKEN = right before, wrong after."); R["transitions"] = {}
for f, s in S.items():
    print(f"\n  [{NAMES[f]}]  {'before -> after':46s} {'fixed':>6s} {'BROKEN':>7s} {'net':>6s} | broken because the model now: says 'no difference' / names the wrong option / raises a false alarm"); R["transitions"][f] = {}
    for a, b in (("untrained", "trained"), ("untrained", "trained + graph"), ("trained", "trained + graph"), ("untrained", "untrained + graph")):
        if a not in s.P or b not in s.P: continue
        pa, pb = s.P[a], s.P[b]; fx = (pa != s.g) & (pb == s.g); bk = (pa == s.g) & (pb != s.g); d = s.g != 2; n = len(s.g); miss = bk & d & (pb == 2); wrong = bk & d & (pb != 2); fal = bk & ~d
        R["transitions"][f][f"{a} -> {b}"] = dict(fixed=100 * fx.mean(), broken=100 * bk.mean(), new_missed=100 * miss.mean(), new_wrong=100 * wrong.mean(), new_false_alarm=100 * fal.mean()); print(f"  {'':27s}{a + ' -> ' + b:46s} {100 * fx.mean():6.1f} {100 * bk.mean():7.1f} {100 * (fx.mean() - bk.mean()):+6.1f} | {100 * miss.mean():5.1f} / {100 * wrong.mean():5.1f} / {100 * fal.mean():5.1f}")
# ---------------------------------------------------------------- 5 misled by related training entities
print("\n5. MISLED BY RELATED TRAINING ENTITIES?  'Transfer answer' = what one gets by carrying the verified effects of the training entities over to the new entity along graph similarity (no LLM).")
print("   If a model simply carried evidence over from related entities, it would give the transfer answer; where that answer is wrong, it would be wrong too."); R["misled"] = {}
for f, s in S.items():
    if "graph-similarity transfer, no LLM" not in s.P: continue
    t = s.P["graph-similarity transfer, no LLM"]; bad = t != s.g; good = ~bad; print(f"\n  [{NAMES[f]}]  transfer answer right on {good.sum()} questions, WRONG on {bad.sum()} ({100 * bad.mean():.1f}%)\n  {'arm':30s} {'right when transfer is right':>28s} | when transfer is WRONG: {'truth':>6s} {'transfer answer':>16s} {'third':>6s}"); R["misled"][f] = {}
    for lab in MAIN[:5]:
        if lab not in s.P: continue
        p = s.P[lab]; R["misled"][f][lab] = dict(right_when_right=100 * (p[good] == s.g[good]).mean(), truth=100 * (p[bad] == s.g[bad]).mean(), follows=100 * (p[bad] == t[bad]).mean()); print(f"  {lab:30s} {100 * (p[good] == s.g[good]).mean():28.1f} | {'':23s} {100 * (p[bad] == s.g[bad]).mean():6.1f} {100 * (p[bad] == t[bad]).mean():16.1f} {100 * ((p[bad] != s.g[bad]) & (p[bad] != t[bad])).mean():6.1f}")
    if "untrained" in s.P:
        b0 = s.P["untrained"]; base_ok_bad = bad & (b0 == s.g); print(f"     questions the untrained model had right although the transfer answer is wrong: {base_ok_bad.sum()}")
        for lab in ("trained", "trained + graph"):
            if lab in s.P: p = s.P[lab]; m = base_ok_bad; h = (p[m] == t[m]).mean(); R["misled"][f][lab]["harm_n"] = int(m.sum()); R["misled"][f][lab]["harm_to_transfer"] = 100 * h; print(f"        after '{lab}': still right {100 * (p[m] == s.g[m]).mean():.1f}%, switched to the transfer's wrong answer {100 * h:.1f}%, other error {100 * ((p[m] != s.g[m]) & (p[m] != t[m])).mean():.1f}%")
    q3 = np.quantile(s.maxsim, [1 / 3, 2 / 3]); bins = [("far from every training entity", s.maxsim <= q3[0]), ("middle", (s.maxsim > q3[0]) & (s.maxsim <= q3[1])), ("close to a training entity", s.maxsim > q3[1])]
    print(f"     by graph similarity of the question's entities to the nearest training entity (thirds, cut at {q3[0]:.2f} and {q3[1]:.2f}):  accuracy untrained / trained / trained + graph | broken by training / by training + graph (% of questions)")
    for nm, m in bins:
        if all(x in s.P for x in ("untrained", "trained", "trained + graph")): a, b, c = s.P["untrained"], s.P["trained"], s.P["trained + graph"]; print(f"        {nm:32s} n={m.sum():5d}  {100 * (a[m] == s.g[m]).mean():5.1f} / {100 * (b[m] == s.g[m]).mean():5.1f} / {100 * (c[m] == s.g[m]).mean():5.1f} | {100 * ((a[m] == s.g[m]) & (b[m] != s.g[m])).mean():5.1f} / {100 * ((a[m] == s.g[m]) & (c[m] != s.g[m])).mean():5.1f}")
# ---------------------------------------------------------------- 6 near twins
print("\n6. NEAR-TWIN ENTITIES (two unseen entities of the same cluster, e.g. type 1 and type 2 diabetes)"); R["twins"] = {}
s = S["cross"]; m = s.twin
if m.sum():
    print(f"   (a) asked to choose between the twins themselves: {m.sum()} questions, truth is a named twin in {100 * (s.g[m] != 2).mean():.0f}%"); R["twins"]["between"] = {}
    for lab in MAIN[:5] + ["target statistics only"]:
        if lab in s.P: p = s.P[lab]; d = m & (s.g != 2); R["twins"]["between"][lab] = 100 * (p[m] == s.g[m]).mean(); print(f"       {lab:30s} accuracy {100 * (p[m] == s.g[m]).mean():5.1f} | when one twin is truly stronger (n={d.sum()}): right twin {100 * (p[d] == s.g[d]).mean():5.1f}, wrong twin {100 * ((p[d] != s.g[d]) & (p[d] != 2)).mean():5.1f}, 'no difference' {100 * (p[d] == 2).mean():5.1f}")
s = S["within"]; qi = {(q["pid"], q["fam"], q["a"], q["b"]): i for i, q in enumerate(s.qs)}; byc = collections.defaultdict(set)
for q in s.qs: byc[q["cluster"]].add(q["pid"])
pairs = [(qi[(a,) + k], qi[(b,) + k]) for c, ps in byc.items() for a, b in itertools.combinations(sorted(ps), 2) for k in {x[1:] for x in qi if x[0] == a} if (b,) + k in qi]
if pairs:
    I = np.array([i for i, _ in pairs]); J = np.array([j for _, j in pairs]); df = s.g[I] != s.g[J]; print(f"   (b) the same question asked of both twins: {len(pairs)} question pairs from {sum(len(v) > 1 for v in byc.values())} clusters; the truth differs in {df.sum()} ({100 * df.mean():.0f}%)"); R["twins"]["same_question"] = {}
    for lab in MAIN[:5]:
        if lab in s.P: p = s.P[lab]; both = ((p[I] == s.g[I]) & (p[J] == s.g[J])); same = p[I] == p[J]; R["twins"]["same_question"][lab] = dict(both_right_diff=100 * both[df].mean(), same_answer_diff=100 * same[df].mean(), both_right_same=100 * both[~df].mean()); print(f"       {lab:30s} truth differs: both right {100 * both[df].mean():5.1f}, same answer given to both {100 * same[df].mean():5.1f} | truth equal (n={(~df).sum()}): both right {100 * both[~df].mean():5.1f}")
# ---------------------------------------------------------------- 7 a domain never trained on
print("\n7. A DOMAIN NEVER TRAINED ON (unseen entities AND an unseen kind of evidence)"); R["domain"] = {}
for f, s in S.items():
    R["domain"][f] = {}
    for held, arms in ((("genetics", "drug"), ["untrained", "untrained + graph", "trained on disease only", "trained on disease only + graph", "trained", "trained + graph"]), (("disease",), ["untrained", "untrained + graph", "trained on genetics/drug only", "trained on genetics/drug only + graph", "trained", "trained + graph"])):
        m = np.isin(s.dom, held); print(f"\n  [{NAMES[f]}]  questions about {' + '.join(held)} (n={m.sum()}); commonest answer {100 * max(np.bincount(s.g[m], minlength=3)) / m.sum():.1f}%")
        for lab in arms:
            if lab in s.P: a = s.ci(s.ok(lab), m); R["domain"][f][f"{'+'.join(held)}|{lab}"] = a; ref = s.ci(s.ok(lab) - s.ok("untrained"), m) if "untrained" in s.P and lab != "untrained" else None; print(f"       {lab:40s} {fmt(a)}" + (f"   minus untrained {fmt(ref, True)}" if ref else "") + ("   (reference: this domain WAS in training)" if lab in ("trained", "trained + graph") else ""))
# ---------------------------------------------------------------- 8 where the graph helps
print("\n8. WHERE THE GRAPH HELPS: trained + graph minus trained, by family (percentage points); and by whether the graph has a bridge between the entity and the options"); R["where"] = {}
for f, s in S.items():
    if "trained + graph" not in s.P or "trained" not in s.P: continue
    d = s.ok("trained + graph") - s.ok("trained"); print(f"  [{NAMES[f]}]  " + "  ".join(f"{x} {100 * d[s.fam == x].mean():+.1f} (n={int((s.fam == x).sum())})" for x in sorted(set(s.fam))))
    def strength(q):
        ks = [f"{q['pid']}|{q['fam']}|{q['a']}", f"{q['pid']}|{q['fam']}|{q['b']}"] if f == "within" else [f"{q['pid']}|{q['fam']}|{q['target']}", f"{q['pid_b']}|{q['fam']}|{q['target']}"]; v = [K.PAIRS.get(k, {}).get("f", {}) for k in ks]; return abs((v[0].get("direct", 0) + v[0].get("wj", 0) * 3) - (v[1].get("direct", 0) + v[1].get("wj", 0) * 3))
    st = np.array([strength(q) for q in s.qs]); hi = st > np.median(st); R["where"][f] = dict(by_family={x: 100 * d[s.fam == x].mean() for x in sorted(set(s.fam))}, contrast_high=100 * d[hi].mean(), contrast_low=100 * d[~hi].mean()); print(f"       graph says the two options differ clearly: {100 * d[hi].mean():+.1f} (n={hi.sum()}) | graph says they look alike: {100 * d[~hi].mean():+.1f} (n={(~hi).sum()})")
json.dump(R, open(K.OUT + f"report_{split}.json", "w"), indent=1, default=float)
