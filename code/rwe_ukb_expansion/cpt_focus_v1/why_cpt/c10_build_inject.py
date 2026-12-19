#!/usr/bin/env python3
"""Can continued pre-training put NEW cohort knowledge into the model? (2026-12-03, CPT line continued on GPU_NODE)

Setting. Every UK Biobank effect exists in three disjoint groups of people: the discovery region D (169,508) and the held-out regions H1 + H2. The gold answer of a
test question comes from H1 + H2 only; region D is evidence. Region D alone answers 99.6% of the directional UKB test questions in forced choice (d30 notes), so a
model that had STORED the region-D effects of a test entity and could USE them would answer that entity almost perfectly; the main SFT model reaches 87.
Design. The 26 clusters of UKB test entities are split at random (seed 0) into IN (their region-D effects are written into the training text) and OUT (never in
any text). Validation entities are never in any text either. One run then compares IN vs OUT questions; the QA-only run (same QA rows) is the baseline for both.
  P  'profile' text: every region-D effect of an entity as one sentence (family-specific wording, 4 wordings), shuffled and packed 12 facts per row; 4 versions
     of every entity's profile (different order and wording; knowledge augmentation as in Allen-Zhu & Li, Physics of LMs 3.1). Training entities + IN entities.
     A comparison question then needs the model to recall two stored numbers and compare them.
  C  'comparison' text: for every UKB bank question whose entities are all training or IN entities, the two region-D effects and the region-D conclusion
     (stronger one, or no clear difference if |z| of the difference of absolute sizes < 1.96), one sentence each, packed 5 per row. No question template, no
     options, no letters.
Outputs (why_cpt/data/): inject_P.json, inject_C.json (rows {id, text}), inject_split.json (IN / OUT clusters and entities, counts).
Aggregates of region D only (effect estimates already in grid.json); no patient data."""
import json, math, random, collections, sys, os
D = "/path/to/workspace/CVD_ModelBased/discovery/"; W = os.path.dirname(os.path.abspath(__file__)) + "/"
sys.path.insert(0, D)
G = json.load(open(D + "out/rl/grid.json")); T2 = json.load(open(D + "out/rl/table2.json"))
QB = json.load(open(D + "out/rl/judge_questions.json")) + json.load(open(D + "out/rl/judge_questions_x.json"))
SPLIT = {p: v["split"] for p, v in T2.items()}; CL = {p: v["cluster"] for p, v in T2.items()}
GENE = {}
for q in QB:
    for o in q["options"][:2]:
        if " (" in o and o.startswith("rs"): GENE[o.split(" (")[0]] = o.split(" (")[1].rstrip(")")
tcl = sorted({CL[p] for p in T2 if SPLIT[p] == "test"}); rng = random.Random(0); rng.shuffle(tcl); IN_CL = set(tcl[:len(tcl) // 2]); OUT_CL = set(tcl[len(tcl) // 2:])
IN = {p for p in T2 if SPLIT[p] == "test" and CL[p] in IN_CL}; OUT = {p for p in T2 if SPLIT[p] == "test" and CL[p] in OUT_CL}
ALLOWED = {p for p in T2 if SPLIT[p] == "train"} | IN
def nm(p): return p.split("_", 1)[1] if p[:2] in ("C_", "G_", "R_") else p
def var(r): return f"{r} ({GENE[r]})" if r in GENE else r
CELL = {}
for p, cs in G.items():
    for c in cs:
        if c.get("d") is not None and c.get("se") and math.isfinite(c["d"]): CELL[(p, c["fam"], c["target"])] = c
SRC = "UK Biobank discovery sample"
def fact(p, f, t, d, k):
    """one region-D effect as a sentence; k picks one of four wordings"""
    e = nm(p); x = math.exp(d)
    W4 = {
     "C2D": [f"In the {SRC}, adults who had {e} at baseline were later diagnosed with {t} at {x:.2f} times the age- and sex-standardised rate of adults without it.",
             f"{SRC}: a baseline history of {e} went with a standardised rate ratio of {x:.2f} for a new diagnosis of {t}.",
             f"New {t} after baseline, people with {e} versus people without it ({SRC}): rate ratio {x:.2f}.",
             f"Among {SRC} participants, the rate of later {t} diagnoses was {x:.2f} times as high with prior {e} as without it."],
     "B2C": [f"In the {SRC}, each standard deviation higher baseline {t} went with a hazard ratio of {x:.2f} for a new diagnosis of {e}, adjusted for age and sex.",
             f"{SRC}: baseline {t} predicts new {e} with a hazard ratio of {x:.2f} per SD.",
             f"New {e} after baseline by baseline {t} ({SRC}): hazard ratio {x:.2f} per SD (age and sex adjusted).",
             f"For incident {e}, the age- and sex-adjusted hazard ratio per SD of baseline {t} in the {SRC} was {x:.2f}."],
     "C2B": [f"In the {SRC}, adults with a history of {e} differed from adults without it in {t} by a standardised mean difference of {d:+.2f} SD.",
             f"{SRC}: history of {e} goes with {t} {d:+.2f} SD relative to people without it.",
             f"{t} in people with versus without {e} ({SRC}): standardised mean difference {d:+.2f}.",
             f"The standardised mean difference in {t} between adults with {e} and adults without it was {d:+.2f} SD in the {SRC}."],
     "G2C": [f"In the {SRC}, each extra copy of the counted allele of {var(t)} went with an odds ratio of {x:.2f} for {e}.",
             f"{SRC}: variant {var(t)} and {e}, per-allele odds ratio {x:.2f}.",
             f"{e} by genotype at {var(t)} ({SRC}): odds ratio {x:.2f} per allele.",
             f"The per-allele odds ratio of {e} for {var(t)} was {x:.2f} in the {SRC}."],
     "G2D": [f"In the {SRC}, each extra copy of the counted allele of {var(e)} went with an odds ratio of {x:.2f} for {t}.",
             f"{SRC}: variant {var(e)} and {t}, per-allele odds ratio {x:.2f}.",
             f"{t} by genotype at {var(e)} ({SRC}): odds ratio {x:.2f} per allele.",
             f"The per-allele odds ratio of {t} for {var(e)} was {x:.2f} in the {SRC}."],
     "G2B": [f"In the {SRC}, each extra copy of the counted allele of {var(e)} shifted baseline {t} by {d:+.3f} SD.",
             f"{SRC}: variant {var(e)} changes baseline {t} by {d:+.3f} SD per allele.",
             f"Baseline {t} by genotype at {var(e)} ({SRC}): {d:+.3f} SD per allele.",
             f"The per-allele effect of {var(e)} on baseline {t} was {d:+.3f} SD in the {SRC}."],
     "R2B": [f"In the {SRC}, after a first prescription of {e}, {t} changed by {d:+.2f} SD relative to matched people who did not start it.",
             f"{SRC}: starting {e} goes with a change in {t} of {d:+.2f} SD against matched non-starters.",
             f"Change in {t} after the first {e} prescription ({SRC}): {d:+.2f} SD versus matched non-starters.",
             f"Relative to matched non-starters, first-time {e} users showed a {d:+.2f} SD change in {t} in the {SRC}."]}
    return W4[f][k]
# ---- P: profiles
rngP = random.Random(1); P = []; nfacts = collections.Counter()
for p in sorted(ALLOWED):
    facts = [(f, t, c["d"]) for (q, f, t), c in CELL.items() if q == p]; nfacts["IN" if p in IN else "train"] += len(facts)
    for v in range(4):
        fs = facts[:]; rngP.shuffle(fs)
        for j in range(0, len(fs), 12):
            P.append(dict(id=f"P|{p}|{v}|{j // 12}", entity=p, text=" ".join(fact(p, f, t, d, rngP.randrange(4)) for f, t, d in fs[j:j + 12])))
# ---- C: comparisons of region-D effects for the bank questions
rngC = random.Random(2); stm = collections.defaultdict(list); ncmp = collections.Counter(); agree = collections.Counter()
for q in QB:
    ents = [q["pid"]] + ([q["pid_b"]] if "pid_b" in q else [])
    if not all(e in ALLOWED for e in ents): continue
    f = q["fam"]
    if "pid_b" in q: cells = [(q["pid"], f, q["target"]), (q["pid_b"], f, q["target"])]; names = [q["a"], q["b"]]
    else: cells = [(q["pid"], f, q["a"]), (q["pid"], f, q["b"])]; names = [q["a"], q["b"]]
    if not all(c in CELL for c in cells): continue
    ca, cb = CELL[cells[0]], CELL[cells[1]]; z = (abs(ca["d"]) - abs(cb["d"])) / math.hypot(ca["se"], cb["se"]); verdict = 0 if z >= 1.96 else 1 if z <= -1.96 else 2
    shown = [var(n) if f in ("G2C",) and "pid_b" not in q else (var(n) if f == "G2D" and "pid_b" in q else n) for n in names]
    o = [0, 1]; rngC.shuffle(o); k = rngC.randrange(4)
    s = " ".join(fact(*cells[i], CELL[cells[i]]["d"], k) for i in o)
    if verdict == 2: s += f" So {shown[0]} and {shown[1]} show no clear difference in the strength of the association." if rngC.random() < .5 else f" The two associations, {shown[1]} and {shown[0]}, are of about the same size."
    else: w, l = shown[verdict], shown[1 - verdict]; s += f" So the association is stronger for {w} than for {l}." if rngC.random() < .5 else f" Of the two, {w} is further from no effect than {l}."
    stm[q["pid"]].append(s); ncmp["IN" if q["pid"] in IN else "train"] += 1
    if q["split"] == "test": agree[(int(q["gold"]), verdict)] += 1
C = []
for p in sorted(stm):
    ss = stm[p][:]; rngC.shuffle(ss)
    for j in range(0, len(ss), 5): C.append(dict(id=f"C|{p}|{j // 5}", entity=p, text=" ".join(ss[j:j + 5])))
json.dump(P, open(W + "data/inject_P.json", "w")); json.dump(C, open(W + "data/inject_C.json", "w"))
info = dict(in_clusters=sorted(IN_CL), out_clusters=sorted(OUT_CL), in_entities=sorted(IN), out_entities=sorted(OUT), rows_P=len(P), rows_C=len(C), facts=dict(nfacts), comparisons=dict(ncmp),
            test_IN_gold_vs_D_verdict={f"{a}->{b}": n for (a, b), n in sorted(agree.items())})
json.dump(info, open(W + "data/inject_split.json", "w"), indent=1)
print({k: v for k, v in info.items() if k not in ("in_entities", "out_entities")}); print("example P:", P[0]["text"][:600]); print("example C:", C[0]["text"][:600])
