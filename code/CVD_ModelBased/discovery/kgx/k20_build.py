#!/usr/bin/env python3
"""KG bridge, step 2 — for every mapped item (condition, biomarker, variant gene, drug class) build its graph profile, and for every (entity, target) pair of the effect grid build the bridge between the two:
  gene level      genes associated with a disease or trait (Open Targets overall and genetic association, QTL colocalisation; text-mined and drug-target-derived associations are left out), drug targets
  pathway level   Reactome pathways of the top genes
  phenotype level HPO phenotypes of a disease (Monarch / Open Targets)
  curated links   disease-disease relations (is-a, has-feature, resembles, similar by genes or phenotypes), "disease has phenotype <the other condition>"
No cohort data are read.   Usage: python kgx/k20_build.py  ->  out/kgx/{items.json, pairs.json, entity_sim.json}"""
import os, sys, json, math, collections
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq, pyarrow.compute as pc
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); KG = "/path/to/knowledge_graph/"; OUT = ROOT + "/out/kgx/"; M = json.load(open(OUT + "map.json"))
FIX = {"back_pain": ["HP_0003418"], "electrolyte_disorder": ["HP_0002902"], "falls_syncope": ["HP_0001279"], "gi_bleeding": ["HP_0002239"], "inguinal_hernia": ["HP_0000023"], "polymyalgia_giant_cell_arteritis": ["EFO_1001209", "EFO_0008518"], "sepsis": ["HP_0100806"], "urinary_incontinence": ["HP_0000020"],
       "varicose_veins": ["HP_0002619", "MONDO_0008638"], "vertigo": ["HP_0002321"], "blood_cancer": ["MONDO_0005059", "EFO_0000574"], "self_harm": ["EFO_0004320", "EFO_0004321"], "conduction_disorder": ["MONDO_0000992"], "haemochromatosis": ["MONDO_0006507", "EFO_0006513"], "tinnitus": ["HP_0000360"],
       "personality_disorder": ["HP_0012075", "MONDO_0002028"], "infective_endocarditis": ["EFO_0000465", "MONDO_0000565"], "mitral_valve_disease": ["MONDO_0004910", "EFO_0009557"], "alcohol_disorder": ["MONDO_0007079"], "pressure_ulcer": ["EFO_0007067", "HP_0012399"]}
BFIX = {"lpa": ["EFO_0006925"], "glucose": ["EFO_0004468"], "weight": ["EFO_0004338"]}
ITEM = {}                                                    # item key -> dict(kind, name, nodes)
for c, v in M["cond"].items(): ITEM["cond:" + c] = dict(kind="cond", name=c, nodes=FIX.get(c) or ([v["id"]] if v else []))
for b, v in M["bio"].items(): ITEM["bio:" + b] = dict(kind="bio", name=b, nodes=BFIX.get(b.replace("_pslope6", "")) or [v["id"]])
for r, v in M["var"].items(): ITEM["var:" + r] = dict(kind="var", name=r, nodes=[x["id"] for x in v])
for d, v in M["drug"].items(): ITEM["drug:" + d] = dict(kind="drug", name=d, nodes=[x["id"] for x in v])
dis_nodes = sorted({n for k, x in ITEM.items() if x["kind"] in ("cond", "bio") for n in x["nodes"]}); drug_nodes = sorted({n for x in ITEM.values() if x["kind"] == "drug" for n in x["nodes"]})
GG = ["GENE_ASSOCIATED_DISEASE", "GENE_GENETIC_ASSOCIATION", "GENE_QTL_COLOCALISED_DISEASE", "GENE_ASSOCIATED_WITH_PHENOTYPE"]; DD = ["DISEASE_SIMILAR_BY_GENES", "DISEASE_SIMILAR_BY_PHENOTYPES", "DISEASE_IS_A", "DISEASE_HAS_FEATURE_DISEASE", "DISEASE_RESEMBLES", "DISEASE_HAS_PHENOTYPE"]
cache = OUT + "edges_bridge.parquet"
if not os.path.exists(cache):
    S1 = pa.array(dis_nodes); S2 = pa.array(drug_nodes); pf = pq.ParquetFile(KG + "edges.parquet"); parts = []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=["head", "tail", "head_type", "tail_type", "relation_group", "source", "score"]); rg = t["relation_group"]
        m1 = pc.and_(pc.is_in(rg, value_set=pa.array(GG + DD)), pc.or_(pc.is_in(t["head"], value_set=S1), pc.is_in(t["tail"], value_set=S1))); m2 = pc.equal(rg, "IN_PATHWAY"); m3 = pc.and_(pc.equal(rg, "DRUG_TARGETS_GENE"), pc.is_in(t["head"], value_set=S2))
        parts.append(t.filter(pc.or_(pc.or_(m1, m2), m3)))
    pa.concat_tables(parts).to_pandas().to_parquet(cache)
E = pd.read_parquet(cache); N = pq.read_table(KG + "nodes.parquet", columns=["id", "type", "name"]).to_pandas(); NAME = dict(zip(N.id, N.name)); TYPE = dict(zip(N.id, N.type)); print("bridge edges", len(E), dict(E.relation_group.value_counts()))
W = {"GENE_ASSOCIATED_DISEASE": 1.0, "GENE_GENETIC_ASSOCIATION": 1.0, "GENE_QTL_COLOCALISED_DISEASE": 0.7, "GENE_ASSOCIATED_WITH_PHENOTYPE": 1.0}
ge = E[E.relation_group.isin(GG) & (E.head_type == "Gene")].copy(); ge["s"] = ge.score.fillna(0.3).clip(0, 1) * ge.relation_group.map(W); gp = ge.groupby(["tail", "head"]).s.max()
node_genes = collections.defaultdict(dict)
for (d, g), s in gp.items(): node_genes[d][g] = float(s)
pw = E[E.relation_group == "IN_PATHWAY"]; gene_pw = pw.groupby("head")["tail"].apply(set).to_dict(); pw_size = pw.groupby("tail")["head"].nunique().to_dict()
tg = E[E.relation_group == "DRUG_TARGETS_GENE"]; drug_tg = tg.groupby("head")["tail"].apply(set).to_dict()
ph = E[(E.relation_group == "DISEASE_HAS_PHENOTYPE")]; node_ph = collections.defaultdict(set)
for h, t in zip(ph["head"], ph["tail"]): node_ph[h].add(t)
dd = E[E.relation_group.isin(DD) & E["head"].isin(dis_nodes) & E["tail"].isin(dis_nodes)]; links = collections.defaultdict(set)
for h, t, r in zip(dd["head"], dd["tail"], dd.relation_group): links[(h, t)].add(r); links[(t, h)].add(r + "~")
LNAME = {"DISEASE_SIMILAR_BY_GENES": "similar by genes", "DISEASE_SIMILAR_BY_PHENOTYPES": "similar by phenotypes", "DISEASE_IS_A": "is a subtype of", "DISEASE_IS_A~": "has subtype", "DISEASE_HAS_FEATURE_DISEASE": "has feature", "DISEASE_HAS_FEATURE_DISEASE~": "is a feature of", "DISEASE_RESEMBLES": "resembles",
         "DISEASE_HAS_PHENOTYPE": "has phenotype", "DISEASE_HAS_PHENOTYPE~": "is a phenotype of", "DISEASE_SIMILAR_BY_GENES~": "similar by genes", "DISEASE_SIMILAR_BY_PHENOTYPES~": "similar by phenotypes", "DISEASE_RESEMBLES~": "resembles"}
def pathways_of(genes):
    c = collections.Counter()
    for g, s in genes:
        for p in gene_pw.get(g, ()):
            if 5 <= pw_size.get(p, 0) <= 300: c[p] += s
    return c
for k, x in ITEM.items():
    if x["kind"] in ("cond", "bio"):
        prof = {}
        for n in x["nodes"]:
            for g, s in node_genes.get(n, {}).items(): prof[g] = max(prof.get(g, 0), s)
        x["genes"] = dict(sorted(prof.items(), key=lambda t: -t[1])[:300]); x["own"] = []; x["pheno"] = sorted({p for n in x["nodes"] for p in node_ph.get(n, ())} | {n for n in x["nodes"] if TYPE.get(n) == "Phenotype"})
    elif x["kind"] == "var": x["own"] = list(x["nodes"]); x["genes"] = {g: 1.0 for g in x["nodes"]}; x["pheno"] = []
    else:                                                  # a drug class: targets weighted by the share of member drugs that hit them
        cnt = collections.Counter(g for n in x["nodes"] for g in drug_tg.get(n, ())); x["own"] = sorted(cnt); x["genes"] = {g: c / len(x["nodes"]) for g, c in cnt.items()}; x["pheno"] = []
    top = sorted(x["genes"].items(), key=lambda t: -t[1])[:50]; x["pw"] = dict(pathways_of(top).most_common(40))
def cos(a, b):
    if not a or not b: return 0.0
    num = sum(v * b[k] for k, v in a.items() if k in b); return num / (math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values())) + 1e-12)
def sym(g): return NAME.get(g, g)
def bridge(u, v):
    """u = entity item, v = target item. Returns (features, facts) where facts are the pieces used for the text."""
    f = dict(mapped=float(bool(u["nodes"]) and bool(v["nodes"])), direct=0.0, direct_rank=0.0, n_direct=0.0, n_shared=0.0, wj=0.0, pw_cos=0.0, ph_shared=0.0, link=0.0); facts = {}
    if not f["mapped"]: return f, facts
    a, b = (u, v) if u["own"] else (v, u) if v["own"] else (None, None)               # a = the gene-like side (variant or drug), b = disease or trait
    if a is not None and not b["own"]:
        hits = sorted(((b["genes"].get(g, 0.0), g) for g in a["own"] if g in b["genes"]), reverse=True)
        if hits:
            rank = 1 + sum(1 for s in b["genes"].values() if s > hits[0][0]); f.update(direct=hits[0][0], n_direct=float(len(hits)), direct_rank=1.0 / rank); facts["direct"] = (sym(hits[0][1]), round(hits[0][0], 2), rank, len(b["genes"]), len(hits))
    elif a is None:
        ta = dict(sorted(u["genes"].items(), key=lambda t: -t[1])[:100]); tb = dict(sorted(v["genes"].items(), key=lambda t: -t[1])[:100]); sh = sorted(((min(ta[g], tb[g]), g) for g in ta if g in tb), reverse=True)
        un = set(u["genes"]) | set(v["genes"]); f["n_shared"] = float(len(sh)); f["wj"] = sum(min(u["genes"].get(g, 0), v["genes"].get(g, 0)) for g in un) / (sum(max(u["genes"].get(g, 0), v["genes"].get(g, 0)) for g in un) + 1e-9)
        facts["shared"] = (len(sh), [sym(g) for _, g in sh[:3]]); ps = set(u["pheno"]) & set(v["pheno"]); f["ph_shared"] = float(len(ps)); facts["pheno"] = (len(ps), [NAME.get(p, p) for p in sorted(ps)[:2]])
        ls = sorted({LNAME[r] for x in u["nodes"] for y in v["nodes"] for r in links.get((x, y), ())} | ({"has phenotype"} if set(v["nodes"]) & set(u["pheno"]) else set()) | ({"is a phenotype of"} if set(u["nodes"]) & set(v["pheno"]) else set()))
        f["link"] = float(bool(ls)); facts["links"] = ls
    f["pw_cos"] = cos(u["pw"], v["pw"]); sp = sorted(((min(u["pw"][p], v["pw"][p]), p) for p in u["pw"] if p in v["pw"]), reverse=True); facts["pw"] = (round(f["pw_cos"], 2), [NAME.get(p, p) for _, p in sp[:2]])
    return f, facts
G = json.load(open(ROOT + "/out/rl/grid.json")); T2 = json.load(open(ROOT + "/out/rl/table2.json")); PRE = {"cond": "cond:", "gene": "var:", "drug": "drug:"}
def ekey(pid): x = T2[pid]; return PRE[x["kind"]] + x["entity"]
def tkey(fam, t): return ("bio:" if fam in ("G2B", "C2B", "B2C", "R2B") else "cond:" if fam in ("G2D", "C2D") else "var:") + t
pairs = {}; miss = collections.Counter()
for pid in G:
    for c in G[pid]:
        u, v = ITEM.get(ekey(pid)), ITEM.get(tkey(c["fam"], c["target"]))
        if u is None or v is None: miss[(c["fam"], "no item")] += 1; continue
        f, facts = bridge(u, v); pairs[f"{pid}|{c['fam']}|{c['target']}"] = dict(f=f, facts=facts)
        if not f["mapped"]: miss[(c["fam"], "unmapped")] += 1
items = {k: dict(kind=x["kind"], name=x["name"], nodes=x["nodes"], node_names=[NAME.get(n, n) for n in x["nodes"]], n_genes=len(x["genes"]), top_genes=[sym(g) for g, _ in sorted(x["genes"].items(), key=lambda t: -t[1])[:6]], n_pheno=len(x["pheno"]), top_pheno=[NAME.get(p, p) for p in x["pheno"][:4]],
                 top_pw=[NAME.get(p, p) for p in list(x["pw"])[:3]]) for k, x in ITEM.items()}
json.dump(items, open(OUT + "items.json", "w"), indent=0); json.dump(pairs, open(OUT + "pairs.json", "w"))
# entity-entity similarity from the graph alone (gene profile cosine, pathway cosine, phenotype Jaccard); used for the "graph-nearest training entity"
ents = sorted(T2); sim = {}
for p in ents:
    u = ITEM[ekey(p)]; row = {}
    for q in ents:
        if q == p or T2[q]["kind"] != T2[p]["kind"]: continue
        v = ITEM[ekey(q)]; pj = len(set(u["pheno"]) & set(v["pheno"])) / (len(set(u["pheno"]) | set(v["pheno"])) or 1); row[q] = round(0.5 * cos(u["genes"], v["genes"]) + 0.3 * cos(u["pw"], v["pw"]) + 0.2 * pj, 4)
    sim[p] = row
json.dump(sim, open(OUT + "entity_sim.json", "w"))
print("items", len(ITEM), "| without any node", [k for k, x in ITEM.items() if not x["nodes"]], "| conditions with fewer than 20 genes", [k for k, x in ITEM.items() if x["kind"] == "cond" and x["nodes"] and len(x["genes"]) < 20], "| drug classes without targets", [k for k, x in ITEM.items() if x["kind"] == "drug" and not x["own"]])
print("pairs", len(pairs), "| not usable:", dict(miss)); fam = collections.defaultdict(list)
for k, v in pairs.items(): fam[k.split("|")[1]].append(v["f"])
for f_, L in sorted(fam.items()): print(f"   {f_}: n={len(L)} mapped {100 * np.mean([x['mapped'] for x in L]):.0f}% | direct>0 {100 * np.mean([x['direct'] > 0 for x in L]):.0f}% | shared genes>0 {100 * np.mean([x['n_shared'] > 0 for x in L]):.0f}% | pathway overlap>0.1 {100 * np.mean([x['pw_cos'] > 0.1 for x in L]):.0f}% | curated link {100 * np.mean([x['link'] for x in L]):.0f}%")
for k in ("C_irritable_bowel|C2D|depression", "C_irritable_bowel|C2D|tobacco_use_disorder", "G_rs6025|G2D|venous_thromboembolism", "C_type2_diabetes|C2B|hba1c", "R_statin|R2B|ldl", "C_type2_diabetes|G2C|rs7903146"): print(k, pairs.get(k))
for k in ("cond:irritable_bowel", "cond:type2_diabetes", "var:rs6025", "drug:statin", "bio:ldl"): print(k, {a: b for a, b in items[k].items() if a not in ("nodes",)})
for p in ("C_irritable_bowel", "C_type2_diabetes", "C_venous_thromboembolism", "G_rs6025", "R_statin"):
    tr = [(s, T2[q]["entity"]) for q, s in sim[p].items() if T2[q]["split"] == "train"]; print(T2[p]["entity"], "-> graph-nearest training entities:", sorted(tr, reverse=True)[:4])
