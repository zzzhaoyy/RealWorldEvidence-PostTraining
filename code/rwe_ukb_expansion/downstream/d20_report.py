#!/usr/bin/env python3
"""Downstream suite: report over every model that has answers in downstream/out/. No patient data.
  1  ladder table: accuracy per test set, ordered by distance from training, with the commonest-answer rate of each set
  2  paired differences against a reference model with 95% intervals (bootstrap over clusters of related entities where the set has them, over questions otherwise)
  3  familiarity: UK Biobank test questions split by how close the test entity is to its nearest TRAINING entity (knowledge-graph similarity), and by kind of entity
  4  question diversity: the div_* models (same 1,800 questions budget, same 300 steps), by what they were trained on
Usage: python d20_report.py  ->  downstream/report.txt, report.json"""
import json, os, glob, collections, itertools, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"
S = json.load(open(HERE + "suite.json")); ID = {x["id"]: x for x in S}; P = {}
for f in sorted(glob.glob(HERE + "out/*.json")):
    d = json.load(open(f))
    if isinstance(d, dict) and "ids" in d and "pred" in d: P[d["name"]] = dict(zip(d["ids"], d["pred"]))
lines = []; J = {}
def L(s=""): print(s); lines.append(s)
def ok(arm, ids): return np.array([P[arm][i] == ID[i]["gold"] for i in ids], float)
def ids_of(pred): return [x["id"] for x in S if pred(x)]
# ---------- reversal pairs
def ukb_rev_groups():
    g = collections.defaultdict(list)
    for x in S:
        if x["set"] == "ukb_test_cross" and x["gold"] in (0, 1) and x["meta"]["target"] != "heart_failure":
            m = x["meta"]; g[(m["family"], frozenset((m["pid"], m["pid_b"])))].append((x["id"], m["pid"] if x["gold"] == 0 else m["pid_b"]))
    return {k: v for k, v in g.items() if len({w for _, w in v}) == 2}
def mimic_rev_groups():
    g = collections.defaultdict(list)
    for x in S:
        if x["set"] == "mimic_rev": g[x["meta"]["group"]].append((x["id"], x["gold"]))
    return g
UR, MR = ukb_rev_groups(), mimic_rev_groups()
def pairs(arm, groups, fam=None):
    v = []
    for k, items in groups.items():
        if fam and (k[0] if isinstance(k, tuple) else k.split("|")[0]) not in fam: continue
        if any(i not in P[arm] for i, _ in items): return float("nan")
        r = {i: P[arm][i] == ID[i]["gold"] for i, _ in items}; v.append(np.mean([r[i] and r[j] for (i, a), (j, b) in itertools.combinations(items, 2) if a != b]))
    return 100 * float(np.mean(v)) if v else float("nan")
# ---------- 1 ladder
COLS = [("seen", "MIMIC seen", lambda x: x["set"].startswith("mimic_seen")), ("ukb_w", "UKB within", lambda x: x["set"] == "ukb_test_within"), ("ukb_x", "UKB cross", lambda x: x["set"] == "ukb_test_cross"),
        ("mim_w", "MIMIC within", lambda x: x["set"] == "mimic_test_within"), ("mim_x", "MIMIC cross", lambda x: x["set"] == "mimic_test_cross"), ("sub", "subgroup", lambda x: x["set"] == "sub_test"),
        ("v4_held", "v4 unseen ent.", lambda x: x["set"] in ("v4", "v4b") and x["meta"]["entity_status"] == "heldout"), ("v4_none", "v4 no entity", lambda x: x["set"] in ("v4", "v4b") and x["meta"]["entity_status"] == "no_entity"),
        ("v4_train", "v4 train ent.", lambda x: x["set"] in ("v4", "v4b") and x["meta"]["entity_status"] == "train"), ("v3_held", "v3 unseen ent.", lambda x: x["set"] == "v3" and x["meta"]["entity_status"] != "train"),
        ("medqa", "MedQA", lambda x: x["set"] == "medqa"), ("medmcqa", "MedMCQA", lambda x: x["set"] == "medmcqa"), ("pubmedqa", "PubMedQA", lambda x: x["set"] == "pubmedqa")]
IDS = {k: ids_of(f) for k, _, f in COLS}
ORDER = ["base", "cpt2139", "ukb_only", "mimic_only", "sft_s0", "sft_s1", "cpt_sft_s0", "sft_mix", "sft_perm", "sft_all", "sft_max", "rl_v2", "base14", "sft14"]; arms = [a for a in ORDER if a in P] + sorted(a for a in P if a not in ORDER and not a.startswith("div_"))
NAME = dict(base="untrained 7B", cpt2139="CPT only (2,139 steps)", ukb_only="SFT, UK Biobank only (8.9k)", mimic_only="SFT, MIMIC only (10.6k)", sft_s0="SFT, both cohorts (9.6k), seed 0", sft_s1="SFT, both cohorts (9.6k), seed 1", cpt_sft_s0="CPT -> SFT (9.6k)",
            sft_all="SFT, both cohorts (19.6k)", sft_max="SFT, everything (24.4k, + subgroup form)", rl_v2="SFT (9.6k) -> RL on 10k more", sft_mix="SFT (9.6k) + 1k general medical QA", sft_perm="SFT (9.6k), options in random order", base14="untrained 14B", sft14="SFT 14B (9.6k)")
L("1. LADDER. Accuracy (%) per test set; 'pairs' = both questions of a reversal pair right. All test entities are unseen except in the first column.")
L(f"{'':44s}" + "".join(f"{n[:13]:>14s}" for _, n, _ in COLS) + f"{'UKB pairs':>11s}{'MIMIC pairs':>12s}")
L(f"{'commonest answer':44s}" + "".join(f"{100 * max(collections.Counter(ID[i]['gold'] for i in IDS[k]).values()) / len(IDS[k]):14.1f}" for k, _, _ in COLS) + f"{0:11.1f}{0:12.1f}")
L(f"{'number of questions':44s}" + "".join(f"{len(IDS[k]):14d}" for k, _, _ in COLS) + f"{len(UR):11d}{len(MR):12d}")
for a in arms:
    full = all(i in P[a] for i in IDS["medqa"]); row = {k: (100 * ok(a, IDS[k]).mean() if all(i in P[a] for i in IDS[k]) else float("nan")) for k, _, _ in COLS}; row["ukb_pairs"] = pairs(a, UR); row["mimic_pairs"] = pairs(a, MR); J[a] = row
    L(f"{NAME.get(a, a):44s}" + "".join(f"{row[k]:14.1f}" for k, _, _ in COLS) + f"{row['ukb_pairs']:11.1f}{row['mimic_pairs']:12.1f}")
L(f"UKB reversal pairs by family (groups: {dict(collections.Counter(k[0] for k in UR))}):")
for a in arms: L(f"   {NAME.get(a, a):41s}" + " ".join(f"{f} {pairs(a, UR, [f]):5.1f}" for f in sorted({k[0] for k in UR})))
# ---------- 2 paired differences
def clusters(x):
    m = x["meta"]
    if x["set"].startswith("ukb_test"): return [m["cluster"]] + ([m["cluster_b"]] if "cluster_b" in m else [])
    if x["set"].startswith("mimic"): return list(m["clusters"])
    if x["set"] == "sub_test": return [m["cluster"]]
    if x["set"] in ("v4", "v4b", "v3") and m.get("entities"): return [m["entities"][0]]
    return [x["id"]]
def boot(ids, v, n=2000, seed=0):
    cl = [clusters(ID[i]) for i in ids]; names = sorted({c for cs in cl for c in cs}); ix = {c: k for k, c in enumerate(names)}; rng = np.random.default_rng(seed); out = []
    if len(names) == len(ids):
        for _ in range(n): b = rng.integers(0, len(ids), len(ids)); out.append(v[b].mean())
    else:
        C = [[ix[c] for c in cs] for cs in cl]
        for _ in range(n):
            m = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)); w = np.array([np.prod(m[c]) for c in C], float)
            if w.sum() > 0: out.append((w * v).sum() / w.sum())
    return 100 * v.mean(), 100 * np.percentile(out, 2.5), 100 * np.percentile(out, 97.5)
L("\n2. PAIRED DIFFERENCES (percentage points, 95% interval)")
CMP = [("sft_s0", "base"), ("sft_all", "base"), ("sft_max", "base"), ("sft_all", "sft_s0"), ("sft_max", "sft_all"), ("sft_mix", "sft_s0"), ("sft_mix", "base"), ("sft_perm", "sft_s0"), ("sft_perm", "base"), ("rl_v2", "sft_s0"), ("rl_v2", "sft_all"), ("cpt_sft_s0", "sft_s0"), ("sft14", "base14"), ("sft14", "sft_s0")]
for a, b in CMP:
    if a not in P or b not in P: continue
    cells = []
    for k, n, _ in COLS:
        if not all(i in P[a] and i in P[b] for i in IDS[k]): continue
        d = boot(IDS[k], ok(a, IDS[k]) - ok(b, IDS[k])); cells.append(f"{n} {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]"); J.setdefault("diff", {})[f"{a}-{b}|{k}"] = d
    L(f"  {NAME.get(a, a)}  minus  {NAME.get(b, b)}:"); [L("      " + " | ".join(cells[i:i + 4])) for i in range(0, len(cells), 4)]
# ---------- 3 familiarity
SIM = json.load(open(D + "out/kgx/entity_sim.json")); T2 = json.load(open(D + "out/rl/table2.json")); TR = [p for p in T2 if T2[p]["split"] == "train"]
fam_of = {p: max([SIM.get(p, {}).get(t, 0.0) for t in TR] or [0.0]) for p in T2 if T2[p]["split"] == "test"}
U = [x for x in S if x["set"] in ("ukb_test_within", "ukb_test_cross")]
def fam_q(x): m = x["meta"]; return min(fam_of.get(m["pid"], 0.0), fam_of.get(m.get("pid_b", m["pid"]), 0.0))
fq = np.array([fam_q(x) for x in U]); cut = np.quantile(sorted(fam_of.values()), [1 / 3, 2 / 3]); binq = np.digitize(fq, cut); uid = [x["id"] for x in U]
L(f"\n3. FAMILIARITY. UK Biobank test questions by similarity of the test entity to its nearest training entity (knowledge-graph similarity; cut points {cut.round(3).tolist()} = terciles over the {len(fam_of)} test entities)")
show = [a for a in ("base", "sft_s0", "sft_all", "sft_max", "rl_v2") if a in P]
L(f"  {'':34s}{'questions':>10s}" + "".join(f"{NAME.get(a, a)[:22]:>24s}" for a in show))
for b, lab in enumerate(("least familiar third", "middle third", "most familiar third")):
    m = binq == b; L(f"  {lab:34s}{int(m.sum()):10d}" + "".join(f"{100 * ok(a, uid)[m].mean():24.1f}" for a in show))
for kind, lab in (("C", "entity = condition"), ("G", "entity = genetic variant"), ("R", "entity = drug class")):
    m = np.array([x["meta"]["pid"][0] == kind for x in U]); L(f"  {lab:34s}{int(m.sum()):10d}" + "".join(f"{100 * ok(a, uid)[m].mean():24.1f}" for a in show))
if "rl_v2" in P and "sft_s0" in P:
    for b, lab in enumerate(("least familiar third", "middle third", "most familiar third")):
        m = binq == b; ids = [i for i, k in zip(uid, m) if k]; d = boot(ids, ok("rl_v2", ids) - ok("sft_s0", ids)); L(f"  RL minus SFT (9.6k), {lab}: {d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]")
# ---------- 4 diversity
DIV = sorted(a for a in P if a.startswith("div_"))
if DIV:
    man = json.load(open(HERE + "train/manifest.json")); core = [x for x in S if x["core"]]
    def arm_key(a): k = a[4:]; return k if k in man else re.sub(r"_s\d+$", "", k)   # a run "<arm>_s<seed>" re-trains the arm's question file with another seed
    def trained_fams(a): return {k.split(":")[2] for k in man[arm_key(a)]["by"] if k.startswith("ukb")}
    def a_(arm, pred): ids = [x["id"] for x in core if pred(x)]; return 100 * ok(arm, ids).mean() if ids else float("nan")
    isU = lambda x: x["set"] in ("ukb_test_within", "ukb_test_cross"); DISF = ("C2D", "C2B", "B2C"); FAR = ("G2B", "G2C", "G2D", "R2B")
    L("\n4. QUESTION DIVERSITY. Every model: 1,800 UK Biobank training questions, 300 steps; all test entities unseen. Columns: UKB test questions of the families the model trained on / of disease families it did NOT train on /")
    L("   of the genetics and drug families / all UKB test; effect-modification form; RWE-Q v4 with unseen or no entity; MIMIC (another cohort, never trained).")
    L(f"  {'model':16s}{'families trained':>26s}{'trained fam':>12s}{'new disease':>12s}{'gen+drug':>10s}{'UKB all':>9s}{'UKB W':>7s}{'UKB X':>7s}{'subgroup':>9s}{'v4':>7s}{'MIMIC':>7s}")
    rows = {}
    for a in ["base"] + DIV:
        if a not in P: continue
        tf = trained_fams(a) if a != "base" else set()
        r = dict(trained=a_(a, lambda x: isU(x) and x["meta"]["family"] in tf), newdis=a_(a, lambda x: isU(x) and x["meta"]["family"] in DISF and x["meta"]["family"] not in tf), far=a_(a, lambda x: isU(x) and x["meta"]["family"] in FAR),
                 all=a_(a, isU), w=a_(a, lambda x: x["set"] == "ukb_test_within"), x=a_(a, lambda x: x["set"] == "ukb_test_cross"), sub=a_(a, lambda x: x["set"] == "sub_test"), v4=a_(a, lambda x: x["set"] in ("v4", "v4b") and x["meta"]["entity_status"] != "train"), mimic=a_(a, lambda x: x["set"].startswith("mimic_test")))
        rows[a] = r; L(f"  {a:16s}{','.join(sorted(tf)) or '-':>26s}{r['trained']:12.1f}{r['newdis']:12.1f}{r['far']:10.1f}{r['all']:9.1f}{r['w']:7.1f}{r['x']:7.1f}{r['sub']:9.1f}{r['v4']:7.1f}{r['mimic']:7.1f}")
    J["diversity"] = rows
    def mean(names, k): v = [rows[n][k] for n in names if n in rows and np.isfinite(rows[n][k])]; return float(np.mean(v)) if v else float("nan")
    K1 = [a for a in DIV if a.startswith("div_K1")]; K2 = [a for a in DIV if a.startswith("div_K2")]
    L("  summary by number of families (means over the models of that size):")
    for lab, names in (("1 family", K1), ("2 families", K2), ("3 disease families", ["div_K3_dis"]), ("all 7 families", ["div_K7_all"])): L(f"    {lab:22s} models {sum(n in rows for n in names)} | UKB all {mean(names, 'all'):5.1f} | disease families not trained {mean(names, 'newdis'):5.1f} | genetics + drug {mean(names, 'far'):5.1f} | subgroup {mean(names, 'sub'):5.1f} | v4 {mean(names, 'v4'):5.1f} | MIMIC {mean(names, 'mimic'):5.1f}")
    L("  leave-one-family-out (accuracy on a disease family by models that did NOT train on it):")
    for f in DISF:
        one = [a for a in K1 if f not in a]; two = [a for a in K2 if f not in a]; g = lambda a: a_(a, lambda x: isU(x) and x["meta"]["family"] == f)
        L(f"    {f}: untrained {g('base') if 'base' in P else float('nan'):5.1f} | trained on ONE other family {np.mean([g(a) for a in one]) if one else float('nan'):5.1f} ({', '.join(a[7:] + ' ' + format(g(a), '.1f') for a in one)}) | on the TWO other families {np.mean([g(a) for a in two]) if two else float('nan'):5.1f} | trained on it: K3 {g('div_K3_dis') if 'div_K3_dis' in P else float('nan'):5.1f}, K7 {g('div_K7_all') if 'div_K7_all' in P else float('nan'):5.1f}")
json.dump(J, open(HERE + "report.json", "w"), indent=1); open(HERE + "report.txt", "w").write("\n".join(lines))
