#!/usr/bin/env python3
"""Far transfer (2026-12-03): question kinds that are NOT in the training data, grouped by a rule, not by name.
Every family of the extra UK Biobank banks (v3 multi-hop many-option questions, v4 target validation / mechanism / subtyping, v4b prediction / drug safety)
and of the effect-modification set (sub_test) gets two properties read off its question definition:
  cell     does the question read a kind of effect cell that the training families contain?  'trained' = condition->new diagnosis rate ratio (C2D),
           condition->measurement SMD (C2B), biomarker->condition HR (B2C), drug->measurement change (R2B), variant->biomarker/condition (G2B/G2D/G2C);
           'new' = anything else (prediction AUC, drug-share, pre-diagnosis trajectories, mediation, safety outcomes, ...)
  operator 'select' = pick the larger of 2 or the largest of k cells of one population (what training does; here with up to 10 options and the entity
           named by a description, e.g. 'the disease for which metformin is the usual first-line drug');
           'sign' = the direction of one cell (which group / class is higher);
           'contrast' = compare the SAME effect between two groups of people (effect modification by age, sex, medication, genotype): needs a difference
           of two effects, which no training question asks for
  Subtype-versus-subtype rate ratios, mediation shares, pre-diagnosis gaps, prediction AUC / calibration and drug-versus-drug safety hazard ratios are 'new' cells.
Accuracy of the answers (as asked: k options, 'no clear difference' where offered) for untrained, SFT (mean of 2 seeds), UKB-only, MIMIC-only, CPT;
reference = commonest answer of the family. Gain SFT - untrained with a question bootstrap (2,000 draws, seed 0; questions of one family often share one
anchor entity, so these intervals are too narrow rather than too wide).
Usage: python d32_far_transfer.py  ->  out/far_transfer.txt / .json"""
import json, collections, numpy as np
H = "/path/to/workspace/rwe_ukb_expansion_20261130/downstream/"
S = json.load(open(H + "suite.json"))
TYPE = {  # family -> (cell, operator), assigned from the full question definitions (printed 2026-12-03); see the docstring for the two rules
 ("v3", "M1"): ("trained", "select"), ("v3", "M3"): ("trained", "select"), ("v3", "M4"): ("trained", "select"), ("v3", "R1"): ("trained", "select"),
 ("v3", "G1"): ("trained", "select"), ("v3", "G2"): ("trained", "select"), ("v3", "M2"): ("new", "select"), ("v3", "P1"): ("new", "select"), ("v3", "P2"): ("new", "select"),
 ("v3", "S1"): ("new", "select"), ("v3", "S2"): ("new", "select"),
 ("v4", "DD3"): ("trained", "select"), ("v4", "DD4"): ("trained", "select"), ("v4", "DM2"): ("trained", "select"), ("v4", "RP2"): ("trained", "select"),
 ("v4", "DD1"): ("trained", "contrast"), ("v4", "DD2"): ("trained", "contrast"), ("v4", "DD5"): ("trained", "contrast"), ("v4", "DM1"): ("trained", "contrast"),
 ("v4", "DM8"): ("trained", "contrast"), ("v4", "RP1"): ("trained", "contrast"), ("v4", "DM7"): ("trained", "sign"), ("v4", "SU3"): ("trained", "sign"),
 ("v4", "DM3"): ("new", "select"), ("v4", "DM5"): ("new", "select"), ("v4", "SU1"): ("new", "select"),
 ("v4", "DM4"): ("new", "contrast"), ("v4", "DM6"): ("new", "contrast"), ("v4", "SU2"): ("new", "contrast"), ("v4", "RP3"): ("new", "contrast"),
 ("v4b", "CP1"): ("new", "select"), ("v4b", "CP3"): ("new", "select"), ("v4b", "SF3"): ("new", "select"), ("v4b", "CP4"): ("new", "sign"), ("v4b", "SF1"): ("new", "sign"),
 ("v4b", "CP2"): ("new", "contrast"), ("v4b", "SF2"): ("new", "contrast"),
 **{("sub_test", f): ("trained", "contrast") for f in ("B2C", "C2B", "C2D", "G2B", "G2C", "G2D", "R2B")}}
ARMS = [("base", ["base"]), ("SFT", ["sft_s0", "sft_s1"]), ("UKB only", ["ukb_only"]), ("MIMIC only", ["mimic_only"]), ("CPT", ["cpt2139"]), ("INV", ["sft_INV"])]
PRED = {}; SC = {}
for _, rs in ARMS:
    for r in rs: d = json.load(open(H + f"out/{r}.json")); PRED[r] = dict(zip(d["ids"], d["pred"])); SC[r] = dict(zip(d["ids"], d["s0"]))
FC = False   # set per pass: False = the answer as asked; True = forced choice between the two named options on questions whose true answer is one of them
def acc(rs, X):
    if not FC: return np.mean([[PRED[r][x["id"]] == x["gold"] for x in X] for r in rs], axis=0)
    return np.mean([[int(np.argmax(SC[r][x["id"]][:2])) == x["gold"] for x in X] for r in rs], axis=0)
rng = np.random.default_rng(0); JJ = {}; lines = []
def L(s=""): print(s, flush=True); lines.append(s)
for FC in (False, True):
  J = dict(families={}, groups={}); JJ["forced" if FC else "asked"] = J
  L("\n######## " + ("FORCED CHOICE between the two named options, questions with a direction only (3-option families); reference = commonest direction" if FC else "ANSWER AS ASKED (k options; 'no clear difference' where offered); reference = commonest answer"))
  FAM = collections.defaultdict(list)
  for x in S:
    k = (x["set"], x["meta"].get("family"))
    if k in TYPE and (not FC or (x["n_opt"] == 3 and x["gold"] in (0, 1))): FAM[k].append(x)
  L(f"{'set':8s} {'family':6s} {'cell':8s} {'operator':9s} {'n':>4s} {'common':>6s} | " + " ".join(f"{a:>10s}" for a, _ in ARMS) + " | SFT - untrained [95%]")
  for k in sorted(FAM, key=lambda k: (TYPE[k][1], TYPE[k][0], k)):
      X = FAM[k]; g = collections.Counter(x["gold"] for x in X); common = 100 * g.most_common(1)[0][1] / len(X); v = {a: acc(rs, X) for a, rs in ARMS}
      d = v["SFT"] - v["base"]; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
      J["families"][f"{k[0]}|{k[1]}"] = dict(cell=TYPE[k][0], operator=TYPE[k][1], n=len(X), common=common, **{a: float(100 * v[a].mean()) for a, _ in ARMS}, gain=[float(100 * d.mean()), float(100 * np.percentile(bs, 2.5)), float(100 * np.percentile(bs, 97.5))])
      L(f"{k[0]:8s} {str(k[1]):6s} {TYPE[k][0]:8s} {TYPE[k][1]:9s} {len(X):4d} {common:6.1f} | " + " ".join(f"{100 * v[a].mean():10.1f}" for a, _ in ARMS) + f" | {100 * d.mean():+5.1f} [{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}]")
  L("\nPooled by type (questions pooled; bootstrap over families, then questions)")
  for cell in ("trained", "new"):
      for op in ("select", "sign", "contrast"):
          ks = [k for k in FAM if TYPE[k] == (cell, op)]
          if not ks: continue
          X = [x for k in ks for x in FAM[k]]; v = {a: acc(rs, X) for a, rs in ARMS}; common = np.mean([100 * collections.Counter(x["gold"] for x in FAM[k]).most_common(1)[0][1] / len(FAM[k]) for k in ks for _ in FAM[k]])
          fam_ix = [[i for i, x in enumerate(X) if (x["set"], x["meta"].get("family")) == k] for k in ks]; d = v["SFT"] - v["base"]; bs = []
          for _ in range(2000):
              pick = [fam_ix[j] for j in rng.integers(0, len(ks), len(ks))]; ix = np.concatenate([np.array(f)[rng.integers(0, len(f), len(f))] for f in pick]); bs.append(d[ix].mean())
          J["groups"][f"{cell}|{op}"] = dict(families=len(ks), n=len(X), common=float(common), **{a: float(100 * v[a].mean()) for a, _ in ARMS}, gain=[float(100 * d.mean()), float(100 * np.percentile(bs, 2.5)), float(100 * np.percentile(bs, 97.5))])
          L(f"  cell {cell:8s} operator {op:9s} families {len(ks):2d} questions {len(X):4d} commonest {common:5.1f} | " + " ".join(f"{a} {100 * v[a].mean():.1f}" for a, _ in ARMS) + f" | SFT - untrained {100 * d.mean():+.1f} [{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}]")
json.dump(JJ, open(H + "out/far_transfer.json", "w"), indent=1); open(H + "out/far_transfer.txt", "w").write("\n".join(lines) + "\n")
