#!/usr/bin/env python3
"""Which link carries answers over to an unseen disease? (2026-12-14, development analysis)
Default --suite test (test entities, development runs). --suite conf repeats the SAME analysis unchanged on validation entities (other runs, other diseases).
Candidate links between an unseen condition Y and the training conditions X. None of them reads an answer about Y:
  comorbid   cohort: log rate ratio of a NEW diagnosis of Y in people with X (X's own row of the effect table), double-centred
  embed      model prior: cosine of the untrained model's hidden state of the two names (g44_embed.py, centred inside the entity kind)
  kg         knowledge graph: 0.5 gene-profile cosine + 0.3 pathway cosine + 0.2 phenotype Jaccard (kgx/k20_build.py, no cohort data)
  placebo    a hash
and one scalar per disease, SEVERITY: the mean |effect| of a disease over the targets of a family.
Two-entity questions ('which of Y1, Y2 has the stronger effect on target t', entity-blind rule = 50 by construction). Rules:
  nb_tgt[link]  the entity whose K nearest training conditions have the larger mean |effect| ON THE SAME TARGET        (specific, leak-free)
  nb_sev[link]  the same neighbours, their mean |effect| on the OTHER targets of the family                          (general level, leak-free)
  own_sev       the entity's own mean |effect| on the other targets of the family (oracle scalar: uses other answers about Y, not the asked cell)
One-entity questions ('which of t1, t2 is affected more by Y'): glob = majority of ALL training conditions, nb[link] = majority of the K neighbours.
Reported with cluster-bootstrap intervals (entity clusters resampled): accuracy of every rule; where the training gain sits; which rule the trained
model follows when two rules disagree; a linear model of the model's choice on all rules at once; the model's own severity ranking of unseen diseases.
Aggregates only. Usage: python g43_links.py [--suite conf] -> out/g_links_<suite>.json"""
import json, os, argparse, collections, hashlib, itertools, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"
ap = argparse.ArgumentParser(); ap.add_argument("--suite", choices=["test", "conf"], default="test"); ap.add_argument("--K", type=int, default=5)
ap.add_argument("--layer", type=int, default=16); ap.add_argument("--draws", type=int, default=1000); a = ap.parse_args(); K = a.K
T = json.load(open(H + ("suite_gtest.json" if a.suite == "test" else "suite_gconf.json"))); ID = {x["id"]: i for i, x in enumerate(T)}
T2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json")); name = {p: v["entity"] for p, v in T2.items()}; kind = {p: v["kind"] for p, v in T2.items()}
TR = {k: [p for p, v in T2.items() if v["split"] == "train" and v["kind"] == k] for k in ("cond", "drug", "gene")}; TC = TR["cond"]; ALLC = [p for p in T2 if kind[p] == "cond"]
cell = {p: {(c["fam"], c["target"]): c["d"] for c in v["cands"]} for p, v in T2.items()}; FAM = {"C2D", "C2B", "B2C", "R2B", "G2B", "G2D", "G2C"}
def hsh(s): return int(hashlib.blake2b(s.encode(), digest_size=6).hexdigest(), 16) / 2 ** 48
# ---- links
raw = {(x, y): cell[x][("C2D", name[y])] for x in TC for y in ALLC if y != x and ("C2D", name[y]) in cell[x]}
rowm = {x: float(np.mean([v for (p, q), v in raw.items() if p == x])) for x in TC if any(p == x for p, q in raw)}; cv = collections.defaultdict(list)
for (p, q), v in raw.items(): cv[q].append(v)
colm = {y: float(np.mean(v)) for y, v in cv.items()}; gm = float(np.mean(list(raw.values())))
KGS = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/kgx/entity_sim.json"))
def embsim(tag, layer):
    z = np.load(H + f"out/g_embed_{tag}.npz"); ids = [str(i) for i in z["ids"]]; li = [int(l) for l in z["layers"]].index(layer); E = z["emb"][:, li, :].astype(np.float64); S = {}
    for k in ("cond", "drug", "gene"):
        ix = [i for i, p in enumerate(ids) if kind[p] == k]; V = E[ix] - E[ix].mean(0); V /= np.linalg.norm(V, axis=1, keepdims=True); C = V @ V.T
        for i_, p in enumerate(ix):
            for j_, q in enumerate(ix): S[(ids[p], ids[q])] = float(C[i_, j_])
    return S
EMB = {"embed": embsim("base", a.layer)}; LAYERS = [int(l) for l in np.load(H + "out/g_embed_base.npz")["layers"]]
for tag in ("full_s2", "bal600_s5"):
    if os.path.exists(H + f"out/g_embed_{tag}.npz"): EMB["embed_" + tag] = embsim(tag, a.layer)
def sim(link, x, y):
    if link == "comorbid": return raw[(x, y)] - rowm[x] - colm[y] + gm if (x, y) in raw else None
    if link == "kg": return KGS.get(y, {}).get(x)
    if link == "placebo": return hsh(f"placebo|{x}|{y}")
    return EMB[link].get((x, y))
_nb = {}
def neighbours(link, y, need, k=None):
    key = (link, y, tuple(need), k)
    if key not in _nb:
        c = sorted([(sim(link, z, y), hsh(f"tie|{z}|{y}"), z) for z in TR[kind[y]] if z != y and sim(link, z, y) is not None and all(n in cell[z] for n in need)], reverse=True)[:k or K]
        _nb[key] = [z for _, _, z in c] if len(c) == (k or K) else None
    return _nb[key]
def sev(z, f, t):
    v = [abs(d) for (ff, tt), d in cell[z].items() if ff == f and tt != t]; return float(np.mean(v)) if v else None
def parse(x):
    tk = x["id"].split("|"); i = [j for j, t in enumerate(tk) if t in FAM][-1]; return tk[i], tk[i + 1:], x["meta"]["type"].split("|")[1]
def col_rule(x, mode, link=None, k=None):
    f, rest, pol = parse(x); t, ents = rest[0], rest[1:3]; sc = []
    for e in ents:
        if mode == "own_sev": s = sev(e, f, t)
        elif mode == "own_cell": s = abs(cell[e][(f, t)]) if (f, t) in cell[e] else None
        else:
            nb = neighbours(link, e, [(f, t)], k)
            if nb is None: return None
            v = [abs(cell[z][(f, t)]) if mode == "nb_tgt" else sev(z, f, t) for z in nb]; s = None if any(u is None for u in v) else float(np.mean(v))
        if s is None: return None
        sc.append(s)
    if sc[0] == sc[1]: return None
    p = int(sc[1] > sc[0]); return p if pol == "str" else 1 - p
def row_rule(x, mode, link=None, k=None):
    f, rest, pol = parse(x); t1, t2 = rest[0], rest[1]; y = x["meta"]["pid"]; need = [(f, t1), (f, t2)]
    Z = [y] if mode == "own_cell" else [z for z in TR[kind[y]] if all(n in cell[z] for n in need)] if mode == "glob" else neighbours(link, y, need, k)
    if not Z or any(n not in cell[z] for z in Z for n in need): return None
    v = sum(np.sign(abs(cell[z][(f, t2)]) - abs(cell[z][(f, t1)])) for z in Z)
    if v == 0: return None
    p = int(v > 0); return p if pol == "str" else 1 - p
# ---- model choices
def choice(nm):
    d = json.load(open(H + f"out/{nm}.json")); ch = np.full(len(T), -1)
    for id_, s0 in zip(d["ids"], d["s0"]): v = np.array(s0[:3]) + np.array(d["s1"][id_][:3]); ch[ID[id_]] = int(v[:2].argmax())
    return ch
if a.suite == "test": MODELS = [("untrained", ["g_test_base"]), ("300 answers", [f"g_BAL_s{s}_r1_test" for s in (0, 1)]), ("1,200 answers", [f"g_BAL_s{s}_r4_test" for s in (0, 1)]), ("control: 1,200, answers permuted keeping the options", ["g_DEFPERM_s0_r4_test"]), ("its true-answer twin", ["g_DEF_s0_r4_test"])]
else: MODELS = [("untrained", ["gr_BASE_test"]), ("300 answers", [f"gc_BAL_s{s}_r1_test" for s in (2, 3, 4)]), ("1,200 answers", [f"gc_BAL_s{s}_r4_test" for s in (2, 3, 4)]), ("all 14,439 answers", [f"gr_FULL_s{s}_test" for s in (2, 3, 4)]), ("control: 300, answers permuted inside type", [f"gd_PERM1{h}_s{s}_test" for h in "AB" for s in (5, 6, 7)]), ("its true-answer twin", [f"gd_DIR1{h}_s{s}_test" for h in "AB" for s in (5, 6, 7)])]
CH = {lab: [choice(f) for f in fs if os.path.exists(H + f"out/{f}.json")] for lab, fs in MODELS}; CH = {k: v for k, v in CH.items() if v}
gold = np.array([x["gold"] for x in T]); rng = np.random.default_rng(0); R = dict(suite=a.suite, K=K, layer=a.layer, models={k: len(v) for k, v in CH.items()})
class Set:
    def __init__(s, idx):
        s.idx = np.array(idx); cl = sorted({c for i in idx for c in (T[i]["meta"]["cluster"], T[i]["meta"].get("cluster_b") or T[i]["meta"]["cluster"])}); cx = {c: j for j, c in enumerate(cl)}; s.ncl = len(cl)
        c1 = np.array([cx[T[i]["meta"]["cluster"]] for i in idx]); c2 = np.array([cx[T[i]["meta"].get("cluster_b") or T[i]["meta"]["cluster"]] for i in idx])
        s.W = [(lambda b: b[c1] * np.where(c2 != c1, b[c2], 1.0))(np.bincount(rng.integers(0, len(cl), len(cl)), minlength=len(cl)).astype(float)) for _ in range(a.draws)]; s.one = np.ones(len(idx)); s.gold = gold[s.idx]
    def est(s, fn):
        v = np.array([fn(w) for w in s.W], float); v = v[~np.isnan(v)]; return [round(float(fn(s.one)), 1), round(float(np.percentile(v, 2.5)), 1), round(float(np.percentile(v, 97.5)), 1)]
    def wm(s, v, w, m=None):
        m = np.ones(len(s.idx), bool) if m is None else m; return 100 * float((w[m] * v[m]).sum() / w[m].sum()) if w[m].sum() > 0 else np.nan
    def acc(s, lab, w, m=None): return float(np.mean([s.wm((c[s.idx] == s.gold).astype(float), w, m) for c in CH[lab]]))
    def agr(s, lab, r, w, m=None): return float(np.mean([s.wm((c[s.idx] == r).astype(float), w, m) for c in CH[lab]]))
def show(t): print(t, flush=True)
# ================= two-entity questions about unseen conditions
LINKS = ["comorbid", "embed", "kg", "placebo"]; Q0 = [i for i, x in enumerate(T) if x["meta"]["type"].startswith("col|") and gold[i] != 2 and all(kind.get(e) == "cond" for e in parse(x)[1][1:3])]
RU = {("own_cell",): {i: col_rule(T[i], "own_cell") for i in Q0}, ("own_sev",): {i: col_rule(T[i], "own_sev") for i in Q0}}
for l in LINKS + [e for e in EMB if e != "embed"]:
    for m in ("nb_tgt", "nb_sev"): RU[(m, l)] = {i: col_rule(T[i], m, l) for i in Q0}
CORE = [("own_sev",)] + [(m, l) for l in LINKS for m in ("nb_tgt", "nb_sev")]; Q = [i for i in Q0 if all(RU[r][i] is not None for r in CORE)]; S = Set(Q); r_ = {k: np.array([v[i] if v[i] is not None else -1 for i in Q]) for k, v in RU.items()}
show(f"[{a.suite}] two-entity questions about unseen conditions: {len(Q0)} directional, {len(Q)} with every rule defined, {S.ncl} clusters | self-test own cell reproduces gold: {100 * np.mean(r_[('own_cell',)] == S.gold):.1f}")
R["col"] = dict(questions=len(Q), all_directional=len(Q0), clusters=S.ncl, rules={}, models={}, head_to_head={}, strata={})
show("  rule accuracy (entity-blind rule = 50):")
for k in CORE:
    R["col"]["rules"]["|".join(k)] = e = S.est(lambda w: S.wm((r_[k] == S.gold).astype(float), w)); show(f"    {'|'.join(k):18s} {e}")
R["col"]["embed_by_layer"] = {}
for L in LAYERS:
    EMB["_L"] = embsim("base", L); rr = {i: col_rule(T[i], "nb_tgt", "_L") for i in Q}; _nb_keys = [k for k in _nb if k[0] == "_L"]
    for k in _nb_keys: del _nb[k]
    R["col"]["embed_by_layer"][L] = round(100 * float(np.mean([rr[i] == gold[i] for i in Q if rr[i] is not None])), 1)
show(f"    nb_tgt|embed by layer (point estimates): {R['col']['embed_by_layer']}")
for k in [k for k in RU if k[-1].startswith("embed_")]:
    ok = np.array([RU[k][i] is not None for i in Q]); R["col"]["rules"]["|".join(k)] = e = S.est(lambda w: S.wm((r_[k] == S.gold).astype(float), w, ok)); show(f"    {'|'.join(k):18s} {e}  (representation of a TRAINED model)")
sevr = r_[("own_sev",)] == S.gold; R["col"]["share_severity_decides"] = round(100 * float(sevr.mean()), 1)
show(f"  models (accuracy | where own severity decides the answer [{100 * sevr.mean():.1f}% of questions] | where it points the wrong way):")
for lab in CH:
    R["col"]["models"][lab] = m = dict(accuracy=S.est(lambda w: S.acc(lab, w)), severity_right=S.est(lambda w: S.acc(lab, w, sevr)), severity_wrong=S.est(lambda w: S.acc(lab, w, ~sevr)),
        gain=S.est(lambda w: S.acc(lab, w) - S.acc("untrained", w)), gain_severity_right=S.est(lambda w: S.acc(lab, w, sevr) - S.acc("untrained", w, sevr)), gain_severity_wrong=S.est(lambda w: S.acc(lab, w, ~sevr) - S.acc("untrained", w, ~sevr)), follows={})
    show(f"    {lab:20s} {m['accuracy']} | {m['severity_right']} | {m['severity_wrong']} | gain {m['gain']}, severity right {m['gain_severity_right']}, wrong {m['gain_severity_wrong']}")
nbr = r_[("nb_tgt", "comorbid")] == S.gold; R["col"]["severity_wrong_stratum"] = dict(n=int((~sevr).sum()), rules={"|".join(k): S.est(lambda w: S.wm((r_[k] == S.gold).astype(float), w, ~sevr)) for k in CORE if k != ("own_sev",)},
    models_when_comorbid_neighbours_right={lab: S.est(lambda w: S.acc(lab, w, ~sevr & nbr)) for lab in CH}, models_when_comorbid_neighbours_wrong={lab: S.est(lambda w: S.acc(lab, w, ~sevr & ~nbr)) for lab in CH})
show(f"  inside the {int((~sevr).sum())} questions where severity points the wrong way: rules {R['col']['severity_wrong_stratum']['rules']}")
show(f"    model accuracy there when the comorbid neighbours are right: {R['col']['severity_wrong_stratum']['models_when_comorbid_neighbours_right']} | when wrong: {R['col']['severity_wrong_stratum']['models_when_comorbid_neighbours_wrong']}")
show("  agreement of the model with each rule, and accuracy where the rule is right / wrong:")
for k in CORE:
    right = r_[k] == S.gold
    for lab in CH:
        R["col"]["models"][lab]["follows"]["|".join(k)] = f = dict(agreement=S.est(lambda w: S.agr(lab, r_[k], w)), rule_right=S.est(lambda w: S.acc(lab, w, right)), rule_wrong=S.est(lambda w: S.acc(lab, w, ~right)))
    show(f"    {'|'.join(k):18s} " + " | ".join(f"{lab}: agrees {R['col']['models'][lab]['follows']['|'.join(k)]['agreement'][0]:5.1f}, right {R['col']['models'][lab]['follows']['|'.join(k)]['rule_right'][0]:5.1f}, wrong {R['col']['models'][lab]['follows']['|'.join(k)]['rule_wrong'][0]:5.1f}" for lab in CH))
show("  head to head: questions where rule A and rule B disagree (share of A right | model agrees with A):")
PAIRS = [(("nb_tgt", "comorbid"), ("nb_tgt", "embed")), (("nb_tgt", "comorbid"), ("nb_tgt", "kg")), (("nb_tgt", "embed"), ("nb_tgt", "kg")), (("nb_tgt", "comorbid"), ("nb_sev", "comorbid")), (("nb_tgt", "embed"), ("nb_sev", "embed")),
         (("own_sev",), ("nb_tgt", "comorbid")), (("own_sev",), ("nb_sev", "comorbid")), (("nb_tgt", "comorbid"), ("nb_tgt", "placebo"))]
for A, B in PAIRS:
    dis = r_[A] != r_[B]; key = "|".join(A) + " vs " + "|".join(B)
    R["col"]["head_to_head"][key] = h = dict(n=int(dis.sum()), A_right=S.est(lambda w: S.wm((r_[A] == S.gold).astype(float), w, dis)), model_with_A={lab: S.est(lambda w: S.agr(lab, r_[A], w, dis)) for lab in CH})
    show(f"    {key:44s} n {h['n']:5d} | A right {h['A_right']} | " + " | ".join(f"{lab} {h['model_with_A'][lab]}" for lab in CH))
# linear model of the model's choice (+1 = first entity) on every rule at once
X = np.column_stack([np.where(r_[k] == 0, 1.0, -1.0) for k in [("nb_tgt", "comorbid"), ("nb_tgt", "embed"), ("nb_tgt", "kg"), ("nb_sev", "comorbid"), ("own_sev",)]] + [np.where(S.gold == 0, 1.0, -1.0), np.ones(len(Q))])
XN = ["nb_tgt|comorbid", "nb_tgt|embed", "nb_tgt|kg", "nb_sev|comorbid", "own_sev", "the answer itself"]; R["col"]["choice_model"] = {}
show("  linear model of the model's choice on all rules at once (coefficient x 100; +100 = always follows, the others held fixed):")
for lab in CH:
    def fit(w, lab=lab):
        b = np.zeros(X.shape[1])
        for c in CH[lab]:
            y = np.where(c[S.idx] == 0, 1.0, -1.0); sw = np.sqrt(w); b += np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        return 100 * b / len(CH[lab])
    B = np.array([fit(w) for w in S.W]); b0 = fit(S.one); R["col"]["choice_model"][lab] = {n: [round(float(b0[j]), 1), round(float(np.percentile(B[:, j], 2.5)), 1), round(float(np.percentile(B[:, j], 97.5)), 1)] for j, n in enumerate(XN)}
    show(f"    {lab:20s} " + " | ".join(f"{n} {R['col']['choice_model'][lab][n]}" for n in XN))
# the model's own ranking of unseen diseases: share of questions in which it calls a disease the stronger one, against the cohort's share
ents = sorted({e for i in Q for e in parse(T[i])[1][1:3]}); ex = {e: j for j, e in enumerate(ents)}; E0 = np.array([ex[parse(T[i])[1][1]] for i in Q]); E1 = np.array([ex[parse(T[i])[1][2]] for i in Q]); strong = np.array([parse(T[i])[2] == "str" for i in Q])
def winshare(ch):
    w = np.zeros(len(ents)); n = np.zeros(len(ents)); first = np.where(strong, ch == 0, ch == 1)
    np.add.at(w, E0, first); np.add.at(w, E1, ~first); np.add.at(n, E0, 1); np.add.at(n, E1, 1); return w / np.maximum(n, 1)
def spear(u, v):
    ru = np.argsort(np.argsort(u)); rv = np.argsort(np.argsort(v)); return float(np.corrcoef(ru, rv)[0, 1])
WT = winshare(S.gold); R["col"]["ranking"] = dict(entities=len(ents), spearman_with_cohort={}, spearman_with_untrained={})
for lab in CH:
    R["col"]["ranking"]["spearman_with_cohort"][lab] = round(float(np.mean([spear(winshare(c[S.idx]), WT) for c in CH[lab]])), 2); R["col"]["ranking"]["spearman_with_untrained"][lab] = round(float(np.mean([spear(winshare(c[S.idx]), winshare(CH["untrained"][0][S.idx])) for c in CH[lab]])), 2)
SEV = np.array([np.mean([abs(d) for (f, t), d in cell[e].items() if f == "C2D"]) for e in ents])
nbsev = np.array([np.mean([np.mean([abs(d) for (f, t), d in cell[z].items() if f == "C2D"]) for z in (neighbours("comorbid", e, []) or TC[:0])] or [np.nan]) for e in ents]); okn = ~np.isnan(nbsev)
R["col"]["ranking"]["cohort_share_vs_own_C2D_severity"] = round(spear(WT, SEV), 2); R["col"]["ranking"]["own_severity_vs_comorbid_neighbours_severity"] = round(spear(SEV[okn], nbsev[okn]), 2)
show(f"  the model's ranking of {len(ents)} unseen diseases (share of questions it calls a disease the stronger one), Spearman with the cohort's ranking: {R['col']['ranking']['spearman_with_cohort']} | with the untrained model's ranking: {R['col']['ranking']['spearman_with_untrained']}")
show(f"  cohort ranking vs the disease's own mean |effect| on new diagnoses: {R['col']['ranking']['cohort_share_vs_own_C2D_severity']} | own severity vs severity of its comorbid neighbours: {R['col']['ranking']['own_severity_vs_comorbid_neighbours_severity']}")
def dth(e): return abs(cell[e][("C2D", "death")]) if ("C2D", "death") in cell[e] else np.nan
DT = np.array([dth(e) for e in ents]); okd = ~np.isnan(DT); R["col"]["ranking"]["spearman_with_death_rate_ratio"] = {lab: round(float(np.mean([spear(winshare(c[S.idx])[okd], DT[okd]) for c in CH[lab]])), 2) for lab in CH}; R["col"]["ranking"]["cohort_share_vs_death_rate_ratio"] = round(spear(WT[okd], DT[okd]), 2)
show(f"  ranking against the disease's rate ratio of death ({int(okd.sum())} diseases): cohort {R['col']['ranking']['cohort_share_vs_death_rate_ratio']} | models {R['col']['ranking']['spearman_with_death_rate_ratio']}")
AN = {}; fam_sev = lambda e, f: (lambda v: float(np.mean(v)) if v else np.nan)([abs(d) for (ff, tt), d in cell[e].items() if ff == f]); se_ = {p: float(np.mean([c["se"] for c in v["cands"] if c["fam"] == "C2D"] or [np.nan])) for p, v in T2.items()}
A_ = np.array([[fam_sev(e, f) for f in ("C2D", "C2B", "B2C", "G2C")] + [dth(e), se_[e]] for e in ALLC]); cols = ["C2D", "C2B", "B2C", "G2C", "death", "mean_se"]
for j in range(1, len(cols)):
    ok = ~np.isnan(A_[:, 0]) & ~np.isnan(A_[:, j]); AN[f"C2D severity vs {cols[j]}"] = [round(spear(A_[ok, 0], A_[ok, j]), 2), int(ok.sum())]
cnt = collections.Counter(t for e in TC for (f, t) in cell[e] if f == "C2D"); best = (0, None, None)
for th in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):                                    # the largest complete block of training conditions x new diagnoses
    tg = [t for t, n in cnt.items() if n >= th * len(TC)]; rows = [e for e in TC if all(("C2D", t) in cell[e] for t in tg)]
    if len(tg) * len(rows) > best[0]: best = (len(tg) * len(rows), tg, rows)
_, tg, rows = best
Mx = np.array([[abs(cell[e][("C2D", t)]) for t in tg] for e in rows]); sv = np.linalg.svd(Mx, compute_uv=False); mu = Mx.mean(); ss = ((Mx - mu) ** 2).sum()
AN["two_way_variance_share_of_|effect|_C2D"] = dict(diseases=len(rows), targets=len(tg), disease_main=round(100 * float(len(tg) * ((Mx.mean(1) - mu) ** 2).sum() / ss), 1), target_main=round(100 * float(len(rows) * ((Mx.mean(0) - mu) ** 2).sum() / ss), 1),
    interaction=round(100 * float(((Mx - Mx.mean(1, keepdims=True) - Mx.mean(0, keepdims=True) + mu) ** 2).sum() / ss), 1), first_singular_share=round(100 * float(sv[0] ** 2 / (sv ** 2).sum()), 1))
R["severity_anatomy"] = AN; show(f"  anatomy of severity over {len(ALLC)} conditions (Spearman, n): {AN}")
# how alike are the links
ys = sorted({e for i in Q for e in parse(T[i])[1][1:3]}); pr = [(x, y) for y in ys for x in TC if sim("comorbid", x, y) is not None]; R["links"] = {}
for A, B in itertools.combinations(["comorbid", "embed", "kg", "placebo"] + [e for e in EMB if e.startswith("embed_")], 2):
    u = np.array([sim(A, x, y) for x, y in pr]); v = np.array([sim(B, x, y) for x, y in pr]); ov = [len(set(neighbours(A, y, [])) & set(neighbours(B, y, []))) for y in ys if neighbours(A, y, []) and neighbours(B, y, [])]
    R["links"][f"{A} vs {B}"] = dict(spearman=round(spear(u, v), 2), shared_of_K=round(float(np.mean(ov)), 2))
show(f"  links compared over {len(pr)} (training, unseen) pairs [Spearman, shared neighbours of {K}; chance {K * K / len(TC):.2f}]: " + " | ".join(f"{k} {v['spearman']}, {v['shared_of_K']}" for k, v in R["links"].items()))
# ================= one-entity questions about unseen conditions
Q0 = [i for i, x in enumerate(T) if x["meta"]["type"].startswith("row|") and gold[i] != 2 and kind[x["meta"]["pid"]] == "cond"]
RR = {("own_cell",): {i: row_rule(T[i], "own_cell") for i in Q0}, ("glob",): {i: row_rule(T[i], "glob") for i in Q0}}
for l in LINKS: RR[("nb", l)] = {i: row_rule(T[i], "nb", l) for i in Q0}
Qr = [i for i in Q0 if all(RR[k][i] is not None for k in RR)]; S = Set(Qr); q_ = {k: np.array([v[i] for i in Qr]) for k, v in RR.items()}; exc = q_[("glob",)] != S.gold
show(f"[{a.suite}] one-entity questions about unseen conditions: {len(Q0)} directional, {len(Qr)} with every rule defined | self-test {100 * np.mean(q_[('own_cell',)] == S.gold):.1f}")
R["row"] = dict(questions=len(Qr), rules={"|".join(k): S.est(lambda w: S.wm((q_[k] == S.gold).astype(float), w)) for k in RR if k != ("own_cell",)}, exceptions_share=round(100 * float(exc.mean()), 1), models={}, head_to_head={})
show(f"  rule accuracy: {R['row']['rules']} | exceptions (answer differs from the majority of training diseases): {R['row']['exceptions_share']}% of questions")
R["row"]["rules_on_exceptions"] = {"|".join(k): S.est(lambda w: S.wm((q_[k] == S.gold).astype(float), w, exc)) for k in RR if k[0] == "nb"}; show(f"  neighbour rules on the exceptions: {R['row']['rules_on_exceptions']}")
for lab in CH:
    R["row"]["models"][lab] = m = dict(accuracy=S.est(lambda w: S.acc(lab, w)), regular=S.est(lambda w: S.acc(lab, w, ~exc)), exceptions=S.est(lambda w: S.acc(lab, w, exc)), gain_exceptions=S.est(lambda w: S.acc(lab, w, exc) - S.acc("untrained", w, exc)))
    show(f"    {lab:20s} accuracy {m['accuracy']} | majority right {m['regular']} | exceptions {m['exceptions']} (gain {m['gain_exceptions']})")
for l in LINKS:
    A = ("nb", l); dis = q_[A] != q_[("glob",)]
    R["row"]["head_to_head"][l] = h = dict(n=int(dis.sum()), nb_right=S.est(lambda w: S.wm((q_[A] == S.gold).astype(float), w, dis)), model_with_nb={lab: S.est(lambda w: S.agr(lab, q_[A], w, dis)) for lab in CH},
        model_right_when_nb_right={lab: S.est(lambda w: S.acc(lab, w, dis & (q_[A] == S.gold))) for lab in CH}, model_right_when_nb_wrong={lab: S.est(lambda w: S.acc(lab, w, dis & (q_[A] != S.gold))) for lab in CH})
    h["nb_minus_majority_all_questions"] = S.est(lambda w: S.wm((q_[A] == S.gold).astype(float), w) - S.wm((q_[("glob",)] == S.gold).astype(float), w))
    show(f"    neighbours[{l}] disagree with the majority: n {h['n']} | neighbours right {h['nb_right']} | neighbours minus majority on all questions {h['nb_minus_majority_all_questions']} | model sides with neighbours " + " | ".join(f"{lab} {h['model_with_nb'][lab][0]}" for lab in CH))
    show(f"        model accuracy there, when the neighbours are right (an exception): " + " | ".join(f"{lab} {h['model_right_when_nb_right'][lab]}" for lab in CH)); show(f"        when the majority is right: " + " | ".join(f"{lab} {h['model_right_when_nb_wrong'][lab]}" for lab in CH))
# ================= drug classes and variants (links without cohort data only, K = 3)
R["other_kinds"] = {}
for kd, pre in (("drug", "R_"), ("gene", "G_")):
    for op in ("col", "row"):
        Q0 = [i for i, x in enumerate(T) if x["meta"]["type"].startswith(op + "|") and gold[i] != 2 and (all(kind.get(e) == kd for e in parse(x)[1][1:3]) if op == "col" else kind[x["meta"]["pid"]] == kd)]
        if not Q0: continue
        fn = (lambda x, l: col_rule(x, "nb_tgt", l, 3)) if op == "col" else (lambda x, l: row_rule(x, "nb", l, 3)); rr = {l: {i: fn(T[i], l) for i in Q0} for l in ("embed", "kg", "placebo")}; gl = {i: row_rule(T[i], "glob") for i in Q0} if op == "row" else None
        Qk = [i for i in Q0 if all(rr[l][i] is not None for l in rr) and (gl is None or gl[i] is not None)]
        if len(Qk) < 30: continue
        S = Set(Qk); o = dict(questions=len(Qk), rules={l: S.est(lambda w: S.wm((np.array([rr[l][i] for i in Qk]) == S.gold).astype(float), w)) for l in rr}, models={lab: S.est(lambda w: S.acc(lab, w)) for lab in CH})
        if gl is not None: o["rules"]["glob"] = S.est(lambda w: S.wm((np.array([gl[i] for i in Qk]) == S.gold).astype(float), w))
        o["follows_embed"] = {lab: S.est(lambda w: S.agr(lab, np.array([rr["embed"][i] for i in Qk]), w)) for lab in CH}; R["other_kinds"][f"{kd}|{op}"] = o
        show(f"[{a.suite}] {kd} {op}: {len(Qk)} questions | rules {o['rules']} | models {o['models']} | agrees with embed neighbours {o['follows_embed']}")
json.dump(R, open(H + f"out/g_links_{a.suite}.json", "w"), indent=1)
