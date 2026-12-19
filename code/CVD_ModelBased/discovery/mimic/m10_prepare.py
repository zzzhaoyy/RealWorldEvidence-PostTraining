#!/usr/bin/env python3
"""MIMIC-IV, step 1 — patient-level matrices for the effect grid. Individual-level output stays in out/mimic/private (mode 700 / 600); this script prints aggregate counts only (cells below 10 are not printed).

Source: the phecode event files of the EHR project (patient, age in days, token); raw token k = row k + 1 of the token table. 364,627 patients, diagnoses + death + sex; no prescriptions, no laboratory values.
Unit of analysis: an adult's FIRST hospital encounter with a recorded diagnosis (the baseline) and every later encounter.
Nodes (the conditions used as entities and as targets), at two levels of the phecode tree: an integer code with everything below it (496 chronic airway obstruction, 480 pneumonia) and a one-decimal code with everything
below it (250.2 type 2 diabetes, 427.2 atrial fibrillation). A patient coded 250.24 therefore has both 250 and 250.2. An integer node is dropped when one child holds at least 85% of its patients (the child stands for it).
Nodes of one integer family are never compared with each other and never split between training and evaluation (see m11, m12). Names come from the phecode definition table.
Pregnancy, congenital, injury and symptom chapters are not used as nodes. A node needs enough patients (see MINB / MINNEW).
Coding-era screen (hard-coded). The hospital changed from ICD-9 to ICD-10 in October 2015 and the event file carries no calendar date. Many phecodes of this file exist in one era only: the two heart-failure codes
428.1 (ICD-9 'congestive heart failure, unspecified') and 428.2 (ICD-10 'heart failure, unspecified') are recorded on the same day in fewer than 10 patients, and 'atrial fibrillation and flutter' appears only
together with 428.2. Two such conditions look as if they excluded each other, or went together, only because of the calendar. The first encounters that carry 428.1 or 428.2 are the only ones whose era is known,
so they are used as a yardstick: a node is kept only if its frequency among the 428.2 encounters and among the 428.1 encounters differs by less than a factor of 2 (and at least 60 such patients have it).
With both conditions of a pair inside that band the era can distort their ratio by about 11% at most (two eras of equal size); the answer rule needs a difference of 20%.
Folds: D / H1 / H2 by a hash of the patient number (one third each), the same role as the three regions of the UK Biobank experiment.
Usage: python mimic/m10_prepare.py  ->  out/mimic/private/matrices.npz, out/mimic/nodes.json"""
import os, sys, json, hashlib, collections
import numpy as np, pandas as pd, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.dirname(HERE), "out", "mimic") + "/"; PRIV = OUT + "private/"; os.makedirs(PRIV, exist_ok=True); os.chmod(OUT, 0o700); os.chmod(PRIV, 0o700)
M = "/path/to/mimic_events/"; MIN_N = 10; MINB = 400; MINNEW = 300
SKIP = {"Pregnancy Complications", "Congenital Anomalies", "Injuries & Poisonings", "Symptoms", "Technical", "Sex", "Race", "Lifestyle & Environment", "Death"}
T = pd.read_csv(M + "assets/phecode_token_category_mimic_v2.csv", dtype={"phecode": str}).set_index("index")
a = np.concatenate([np.fromfile(M + f"data/mimic_v2/mimic_iv_v2_{f}_aligned.bin", dtype=np.uint32).reshape(-1, 3) for f in ("train", "test")])
ev = pd.DataFrame(dict(p=a[:, 0].astype(np.int64), age=a[:, 1].astype(np.int64), tok=a[:, 2].astype(np.int64) + 1)); ev["cat"] = T.category.reindex(ev.tok).values; ev["phe"] = T.phecode.reindex(ev.tok).values
DEF = {k.lstrip("0"): v for k, v in pd.read_csv(M + "assets/phecode_definitions1.2.csv", dtype=str).set_index("phecode").phenotype.items()}     # the definition table writes 008.5, the token table 8.5
famcat = {}
for c, k in zip(T.phecode, T.category):
    if isinstance(c, str) and c != "Special" and isinstance(k, str): famcat.setdefault(c.split(".")[0], k)
def nodes_of(c):
    """the integer node and, for a code with decimals, the one-decimal node"""
    if not isinstance(c, str) or c == "Special" or famcat.get(c.split(".")[0], "Symptoms") in SKIP: return []
    f = c.split(".")[0]; return [f] + ([f + "." + c.split(".")[1][0]] if "." in c else [])
dx = ev[ev.phe.notna() & (ev.cat != "Death")]                                   # every diagnosis event defines encounter dates, whether or not it maps to a node
g = dx.groupby("p").age; first = g.min(); last = g.max(); ndate = dx.drop_duplicates(["p", "age"]).groupby("p").size()
sex = ev[ev.cat == "Sex"].drop_duplicates("p").set_index("p").tok.map({2: 0, 3: 1}); death = ev[ev.cat == "Death"].groupby("p").age.min()
P = pd.DataFrame(dict(first=first, last=last, ndate=ndate)).join(sex.rename("male"), how="left").join(death.rename("death"), how="left")
P = P[(P["first"] >= 18 * 365.25) & P.male.notna()].copy(); P["age0"] = P["first"] / 365.25
P["stratum"] = (np.digitize(P.age0, [40, 50, 60, 70, 80]) * 2 + P.male).astype(int); P["fold"] = [int(hashlib.blake2b(str(i).encode(), digest_size=8).hexdigest(), 16) % 3 for i in P.index]
P["ret"] = (P.ndate >= 2).astype(int); P["fu"] = (P["last"] - P["first"]) / 365.25; P["d365"] = ((P.death - P["first"] >= 0) & (P.death - P["first"] <= 365)).astype(int)
row = pd.Series(np.arange(len(P)), index=P.index); dxn = dx[dx.p.isin(P.index)]; dxn = dxn.assign(node=dxn.phe.map(nodes_of)).explode("node"); dn = dxn[dxn.node.notna()].drop_duplicates(["p", "age", "node"]).merge(P[["first"]], left_on="p", right_index=True)
name = {n: DEF.get(n) for n in dn.node.unique() if isinstance(DEF.get(n), str)}; cat = {n: famcat[n.split(".")[0]] for n in name}
base = dn[dn.age == dn["first"]].drop_duplicates(["p", "node"]); later = dn[dn.age > dn["first"]].groupby(["p", "node"], as_index=False).age.min().merge(P[["first", "last"]], left_on="p", right_index=True)
nb_all = base.node.value_counts(); nb_ret = base[base.p.map(P.ret) == 1].node.value_counts()
bset = set(zip(base.p, base.node)); later = later[[(x, y) not in bset for x, y in zip(later.p, later.node)]]; nnew = later.node.value_counts()
nodes = [n for n in name if nb_ret.get(n, 0) >= MINB and nnew.get(n, 0) >= MINNEW]; redundant = {n for n in nodes if "." not in n and any(m.split(".")[0] == n and "." in m and nb_ret[m] >= 0.85 * nb_ret[n] for m in nodes)}
nodes = sorted([n for n in nodes if n not in redundant], key=lambda c: float(c)); n_before = len(nodes)
b0 = base[base.node.isin(["428.1", "428.2"])]; e9 = set(b0.p[b0.node == "428.1"]) - set(b0.p[b0.node == "428.2"]); e10 = set(b0.p[b0.node == "428.2"]) - set(b0.p[b0.node == "428.1"])
c9 = base[base.p.isin(e9)].node.value_counts(); c10 = base[base.p.isin(e10)].node.value_counts(); era = {n: float(np.log2(((c10.get(n, 0) + 5) / (len(e10) + 10)) / ((c9.get(n, 0) + 5) / (len(e9) + 10)))) for n in nodes}
judged = {n for n in nodes if c9.get(n, 0) + c10.get(n, 0) >= 60}; nodes = [n for n in nodes if n in judged and abs(era[n]) <= 1.0]; col = {n: j for j, n in enumerate(nodes)}
def mat(d, val=None): d = d[d.node.isin(col)]; return sp.csr_matrix((np.ones(len(d)) if val is None else val(d), (row.reindex(d.p).values, d.node.map(col).values)), shape=(len(P), len(nodes)))
B = mat(base); Y = mat(later); R = mat(later, lambda d: ((d["last"] - d.age) / 365.25).values)          # R = follow-up time NOT at risk after a new diagnosis (subtracted from person-time)
sp.save_npz(PRIV + "B.npz", B); sp.save_npz(PRIV + "Y.npz", Y); sp.save_npz(PRIV + "R.npz", R); P.reset_index()[["stratum", "fold", "ret", "fu", "d365", "male", "age0"]].to_parquet(PRIV + "persons.parquet")
for f in os.listdir(PRIV): os.chmod(PRIV + f, 0o600)
meta = {n: dict(name=name[n], category=cat[n], family=n.split(".")[0], era_log2=round(era[n], 3), baseline_all=int(nb_all.get(n, 0)), baseline_returners=int(nb_ret.get(n, 0)), new_later=int(nnew.get(n, 0))) for n in nodes}
json.dump(meta, open(OUT + "nodes.json", "w"), indent=1)
print("adults with a recorded diagnosis", len(P), "| with a later encounter", int(P.ret.sum()), "| died within one year of the first encounter", int(P.d365.sum()), "| per fold", dict(P.fold.value_counts().sort_index()), "| returners per fold", dict(P[P.ret == 1].fold.value_counts().sort_index()))
print("follow-up of returners (years): median %.2f, total %.0f" % (P.fu[P.ret == 1].median(), P.fu[P.ret == 1].sum()), "| age at baseline: median %.0f" % P.age0.median(), "| male %.3f" % P.male.mean())
print("candidate nodes", len(name), "| integer nodes dropped because one child stands for them", len(redundant), "-> kept", len(nodes), "| integer level", sum("." not in n for n in nodes), "(baseline among returners >=", MINB, ", new later diagnoses >=", MINNEW, ")", "| by chapter", dict(collections.Counter(cat[n] for n in nodes)))
print("coding-era screen: first encounters with 428.1 only", len(e9), "| with 428.2 only", len(e10), "| nodes before", n_before, "| too few heart-failure patients to judge", n_before - len(judged), "| outside a factor 2", sum(1 for n in judged if abs(era[n]) > 1.0), "| kept", len(nodes), "(integer level", sum("." not in n for n in nodes), ")")
print("largest:", [(name[n], meta[n]["baseline_returners"], meta[n]["new_later"]) for n in sorted(nodes, key=lambda n: -meta[n]["baseline_returners"])[:12]])
print("smallest:", [(name[n], meta[n]["baseline_returners"], meta[n]["new_later"]) for n in sorted(nodes, key=lambda n: meta[n]["baseline_returners"])[:8]])
