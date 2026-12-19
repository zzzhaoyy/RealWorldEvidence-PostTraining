#!/usr/bin/env python3
"""Transfer matrix between question types (2026-12-03): a data-driven check of how question types should be grouped.

A question type = (cell type, operator). Cell type = which effect table the question reads (the 'family': exposure kind x outcome kind x effect measure).
Operator = how the table is queried: 'row' = one entity, two targets (one-entity form); 'col' = one target, two entities (two-entity form).
Rows of the matrix: training sets of the SAME size (1,800 questions, training entities only) that differ in which types they hold:
    one cell type only (K1_C2D / K1_C2B / K1_B2C, 3 runs each), one operator only over all cell types (F_W = row only, F_X = col only, 1 run each),
    single-cell questions only (F_E: sign or size of ONE effect, 1,709 questions, 1 run), all seven cell types and both operators (K7_all, 3 runs).
Columns: test types on entities never trained on. Value: forced choice between the two directions on the questions with a direction (%), mean over runs.
References per column: untrained model; for the row operator the entity-blind target rule (median |effect| of each target over training entities); coin = 50.
Second table: gain over the untrained model. Third: for each test type, the best single-type training set and whether training on the SAME cell type beats
training on another cell type (the criterion for calling two cell types 'different kinds').
Aggregates only. Usage: python d27_transfer.py -> out/transfer.json"""
import json, os, collections
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"
S = [x for x in json.load(open(H + "suite.json")) if x["set"] in ("ukb_test_within", "ukb_test_cross") and x["gold"] != 2]
T2 = json.load(open(D + "out/rl/table2.json")); _t = collections.defaultdict(list)
for p, v in T2.items():
    if v["split"] == "train":
        for c in v["cands"]: _t[(c["fam"], c["target"])].append(abs(c["d"]))
TYP = {k: float(np.median(v)) for k, v in _t.items()}
def rule(x):
    m = x["meta"]; a, b = TYP.get((m["family"], m["a"])), TYP.get((m["family"], m["b"]))
    return None if a is None or b is None or a == b else float((0 if a > b else 1) == x["gold"])
FAMS = ["C2D", "C2B", "B2C", "R2B", "G2B", "G2D", "G2C"]; COLS = [(f, op) for op in ("row", "col") for f in FAMS]
IDX = {c: [x for x in S if x["meta"]["family"] == c[0] and (x["set"] == "ukb_test_within") == (c[1] == "row")] for c in COLS}
ARMS = [("untrained", ["base"]), ("C2D only", ["div_K1_C2D", "div_K1_C2D_r1", "div_K1_C2D_r2"]), ("C2B only", ["div_K1_C2B", "div_K1_C2B_r1", "div_K1_C2B_r2"]), ("B2C only", ["div_K1_B2C", "div_K1_B2C_r1", "div_K1_B2C_r2"]),
        ("row operator only", ["div_F_W"]), ("col operator only", ["div_F_X"]), ("single-cell only", ["div_F_E"]), ("all 7 x both operators", ["div_K7_all", "div_K7_all_r1", "div_K7_all_r2"])]
def fc(run):
    d = json.load(open(H + f"out/{run}.json")); s = dict(zip(d["ids"], d["s0"])); return {c: 100 * float(np.mean([int(np.argmax(s[x["id"]][:2])) == x["gold"] for x in q])) for c, q in IDX.items()}
V = {n: {c: float(np.mean([r[c] for r in rs])) for c in COLS} for n, rs in ((n, [fc(r) for r in runs]) for n, runs in ARMS)}
RULE = {c: (100 * float(np.mean([r for r in (rule(x) for x in IDX[c]) if r is not None])) if c[1] == "row" else 50.0) for c in COLS}
lines = []
def L(s=""): print(s); lines.append(s)
hdr = f"{'trained on (1,800 questions)':28s} runs | " + " ".join(f"{f:>5s}" for f in FAMS) + "  | " + " ".join(f"{f:>5s}" for f in FAMS)
L("Forced choice on directional test questions, entities never trained on (%).  left block: row operator (one entity, two targets)   right block: col operator (one target, two entities)")
L(hdr); L(f"{'questions':28s}      | " + " ".join(f"{len(IDX[(f, 'row')]):5d}" for f in FAMS) + "  | " + " ".join(f"{len(IDX[(f, 'col')]):5d}" for f in FAMS))
L(f"{'entity-blind rule / coin':28s}      | " + " ".join(f"{RULE[(f, 'row')]:5.1f}" for f in FAMS) + "  | " + " ".join(f"{RULE[(f, 'col')]:5.1f}" for f in FAMS))
for n, runs in ARMS: L(f"{n:28s} {len(runs):4d} | " + " ".join(f"{V[n][(f, 'row')]:5.1f}" for f in FAMS) + "  | " + " ".join(f"{V[n][(f, 'col')]:5.1f}" for f in FAMS))
L("\nGain over the untrained model (points)"); L(hdr)
for n, runs in ARMS[1:]: L(f"{n:28s} {len(runs):4d} | " + " ".join(f"{V[n][(f, 'row')] - V['untrained'][(f, 'row')]:+5.1f}" for f in FAMS) + "  | " + " ".join(f"{V[n][(f, 'col')] - V['untrained'][(f, 'col')]:+5.1f}" for f in FAMS))
L("\nSame cell type versus another cell type (single-cell-type training sets only; gain over untrained, both operators pooled by question count)")
J = dict(runs={n: len(r) for n, r in ARMS}, values={n: {f"{c[0]}|{c[1]}": v for c, v in V[n].items()} for n in V}, rule={f"{c[0]}|{c[1]}": v for c, v in RULE.items()}, n={f"{c[0]}|{c[1]}": len(q) for c, q in IDX.items()}, same_vs_other={})
K1 = {"C2D": "C2D only", "C2B": "C2B only", "B2C": "B2C only"}
def pooled(n, f): w = [len(IDX[(f, o)]) for o in ("row", "col")]; return float(np.average([V[n][(f, o)] - V["untrained"][(f, o)] for o in ("row", "col")], weights=w))
for f in FAMS:
    g = {k: pooled(a, f) for k, a in K1.items()}; J["same_vs_other"][f] = g
    L(f"   test {f}: " + ", ".join(f"trained on {k} {v:+5.1f}" for k, v in g.items()) + (f"   -> same type minus best other type {g[f] - max(v for k, v in g.items() if k != f):+5.1f}" if f in g else "   (no single-type training set of this type)"))
L("\nOperator transfer (all seven cell types in training; gain over untrained, pooled over cell types by question count)")
for n in ("row operator only", "col operator only", "single-cell only", "all 7 x both operators"):
    out = []
    for o in ("row", "col"): w = [len(IDX[(f, o)]) for f in FAMS]; out.append(float(np.average([V[n][(f, o)] - V["untrained"][(f, o)] for f in FAMS], weights=w)))
    J.setdefault("operator", {})[n] = out; L(f"   {n:26s} test row {out[0]:+5.1f}   test col {out[1]:+5.1f}")
open(H + "out/transfer.txt", "w").write("\n".join(lines) + "\n"); json.dump(J, open(H + "out/transfer.json", "w"), indent=1)

# ---------------------------------------------------------------- (2026-12-03, second part) intervals, and a test of the transfer matrix as a definition of variety
# Intervals: entity clusters of the test set resampled (a question counts with the product of the multiplicities of its clusters; 2,000 draws, seed 0); runs of an arm averaged.
# Prediction test: the gains of the single-family arms (K1) are used to PREDICT, family by family, the gains of training sets that were not used to build the matrix
# (the three two-family sets K2 and the three-disease-family set K3; same 1,800 questions, 3 runs each). Three predictors for 'gain on test family j after training on set T':
#   names      own-family gain if j is in T, otherwise 0            (variety = which family names are present; no transfer between names)
#   max        the largest single-family gain on j over the families in T   (coverage of the directed transfer graph)
#   mean       the mean single-family gain on j over the families in T      (families dilute each other)
def cl(x):
    m = x["meta"]; cs = m["clusters"] if "clusters" in m else [m["cluster"]] + ([m["cluster_b"]] if "cluster_b" in m else [])
    return list(dict.fromkeys(str(c) for c in cs))
CN = sorted({c for x in S for c in cl(x)}); CI_ = {c: i for i, c in enumerate(CN)}; Mx = np.full((len(S), 2), len(CN))
for r, x in enumerate(S): Mx[r, :len(cl(x))] = [CI_[c] for c in cl(x)]
FI = {f: np.array([i for i, x in enumerate(S) if x["meta"]["family"] == f]) for f in FAMS}
def vec(run): d = json.load(open(H + f"out/{run}.json")); s = dict(zip(d["ids"], d["s0"])); return np.array([float(int(np.argmax(s[x["id"]][:2])) == x["gold"]) for x in S])
R3 = lambda a: [a, a + "_r1", a + "_r2"]
A2 = {"untrained": ["base"], "C2D": R3("div_K1_C2D"), "C2B": R3("div_K1_C2B"), "B2C": R3("div_K1_B2C"), "C2D+C2B": R3("div_K2_C2D_C2B"), "C2D+B2C": R3("div_K2_C2D_B2C"), "C2B+B2C": R3("div_K2_C2B_B2C"), "C2D+C2B+B2C": R3("div_K3_dis")}
VV = {n: np.mean([vec(r) for r in runs], 0) for n, runs in A2.items()}; NM = list(VV); AM = np.stack([VV[n] for n in NM])
def table(w): return {n: {f: 100 * float((AM[k, FI[f]] * w[FI[f]]).sum() / w[FI[f]].sum()) for f in FAMS} for k, n in enumerate(NM)}
def gains(t): return {n: {f: t[n][f] - t["untrained"][f] for f in FAMS} for n in NM if n != "untrained"}
def predict(g, T, j, how):
    T = T.split("+"); v = [g[i][j] for i in T]
    return (g[j][j] if j in T else 0.0) if how == "names" else max(v) if how == "max" else float(np.mean(v))
HELD = ["C2D+C2B", "C2D+B2C", "C2B+B2C", "C2D+C2B+B2C"]; K1 = ["C2D", "C2B", "B2C"]
def stats(g):
    out = {}
    for f in K1: out[f"own|{f}"] = g[f][f] - max(g[k][f] for k in K1 if k != f)                        # same family minus best other single family
    for how in ("names", "max", "mean"): out[f"mae|{how}"] = float(np.mean([abs(g[T][j] - predict(g, T, j, how)) for T in HELD for j in FAMS]))
    out["mae|max-names"] = out["mae|max"] - out["mae|names"]; out["mae|mean-names"] = out["mae|mean"] - out["mae|names"]; out["mae|max-mean"] = out["mae|max"] - out["mae|mean"]
    for T in K1:
        for j in FAMS: out[f"gain|{T}|{j}"] = g[T][j]
    return out
P0 = stats(gains(table(np.ones(len(S))))); rng = np.random.default_rng(0); BS = collections.defaultdict(list)
for _ in range(2000):
    m = np.append(np.bincount(rng.integers(0, len(CN), len(CN)), minlength=len(CN)), 1).astype(float); w = m[Mx].prod(1)
    if any(w[FI[f]].sum() == 0 for f in FAMS): continue
    for k, v in stats(gains(table(w))).items(): BS[k].append(v)
CIV = {k: [float(P0[k]), float(np.percentile(BS[k], 2.5)), float(np.percentile(BS[k], 97.5))] for k in P0}
L("\nWith intervals (entity clusters resampled, 2,000 draws; both forms pooled). Gain over untrained after training on ONE family:")
for j in FAMS: L(f"   test {j} ({len(FI[j]):4d} q): " + "   ".join(f"{T} {CIV[f'gain|{T}|{j}'][0]:+5.1f} [{CIV[f'gain|{T}|{j}'][1]:+5.1f}, {CIV[f'gain|{T}|{j}'][2]:+5.1f}]" for T in K1))
L("Same family minus the best other single family:")
for f in K1: L(f"   {f}: {CIV[f'own|{f}'][0]:+5.1f} [{CIV[f'own|{f}'][1]:+5.1f}, {CIV[f'own|{f}'][2]:+5.1f}]")
G0 = gains(table(np.ones(len(S))))
L("\nPrediction test on training sets not used for the matrix (two- and three-family sets): observed gain | names / max / mean prediction")
for T in HELD: L(f"   {T:12s} " + "  ".join(f"{j} {G0[T][j]:+5.1f} | {predict(G0, T, j, 'names'):+5.1f} / {predict(G0, T, j, 'max'):+5.1f} / {predict(G0, T, j, 'mean'):+5.1f}" for j in FAMS))
L(f"Mean absolute error over {len(HELD) * len(FAMS)} cells (points): " + ", ".join(f"{h} {CIV['mae|' + h][0]:.1f} [{CIV['mae|' + h][1]:.1f}, {CIV['mae|' + h][2]:.1f}]" for h in ("names", "max", "mean")))
L("Differences in error: " + ", ".join(f"{h} {CIV['mae|' + h][0]:+.1f} [{CIV['mae|' + h][1]:+.1f}, {CIV['mae|' + h][2]:+.1f}]" for h in ("max-names", "mean-names", "max-mean")))
J["ci"] = CIV; J["held"] = {T: {j: dict(observed=G0[T][j], **{h: predict(G0, T, j, h) for h in ("names", "max", "mean")}) for j in FAMS} for T in HELD}; J["draws"] = len(BS["mae|max"])
open(H + "out/transfer.txt", "w").write("\n".join(lines) + "\n"); json.dump(J, open(H + "out/transfer.json", "w"), indent=1)
