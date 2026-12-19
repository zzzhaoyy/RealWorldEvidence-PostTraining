#!/usr/bin/env python3
"""MIMIC-IV, step 2 — the effect grid, in each fold (D, H1, H2). Reads the private matrices; writes ONLY (log ratio, standard error) of cells that pass the release rule; no counts leave this script except the totals printed.

Three kinds of effect, all standardised for age band (6) and sex (2) by Mantel-Haenszel weights:
  COM  comorbidity at the first encounter: odds ratio of having condition t recorded at the first encounter, patients with condition e at that encounter versus patients without (all adults, symmetric in e and t).
  CRS  disease course: rate ratio of a NEW diagnosis of t at a later encounter (per year of follow-up up to the last encounter), patients with e at the first encounter versus without; adults with at least two encounters, free of t at the first.
  MRT  one-year mortality: risk ratio of death within 365 days after the first encounter, patients with e at that encounter versus without (all adults).
Release rule (hard-coded): a cell is written only when every one of its four counts (exposed / unexposed x with / without the outcome), summed over strata within the fold, is at least 10.
Pairs inside one phecode family (same integer code) are never estimated.
Usage: python mimic/m11_grid.py  ->  out/mimic/grid.json  {kind: {entity: {target: {fold: [log ratio, se]}}}}"""
import os, json, collections
import numpy as np, pandas as pd, scipy.sparse as sp
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.dirname(HERE), "out", "mimic") + "/"; PRIV = OUT + "private/"; MIN_N = 10
N = json.load(open(OUT + "nodes.json")); nodes = list(N); keep = [j for j, n in enumerate(nodes) if isinstance(N[n]["category"], str)]
B = sp.load_npz(PRIV + "B.npz").tocsr()[:, keep]; Y = sp.load_npz(PRIV + "Y.npz").tocsr()[:, keep]; R = sp.load_npz(PRIV + "R.npz").tocsr()[:, keep]; P = pd.read_parquet(PRIV + "persons.parquet"); nodes = [nodes[j] for j in keep]; K = len(nodes)
fam = np.array([N[n]["family"] for n in nodes]); same = fam[:, None] == fam[None, :]; FOLD = {"D": 0, "H1": 1, "H2": 2}; G = {k: collections.defaultdict(dict) for k in ("COM", "CRS", "MRT")}; released = collections.Counter(); tried = collections.Counter()
def dense(x): return np.asarray(x.todense()) if sp.issparse(x) else np.asarray(x)
for fname, f in FOLD.items():
    sel = P.fold.values == f
    # ---------------- COM and MRT: all adults of the fold
    num = np.zeros((K, K)); den = np.zeros((K, K)); v1 = np.zeros((K, K)); v2 = np.zeros((K, K)); v3 = np.zeros((K, K)); cnt = np.zeros((4, K, K)); mn = np.zeros(K); md = np.zeros(K); mv = np.zeros(K); mc = np.zeros((4, K))
    for s in range(12):
        ix = np.where(sel & (P.stratum.values == s))[0]; n = len(ix)
        if n < 2: continue
        b = B[ix]; a = dense(b.T @ b); m = np.asarray(b.sum(0)).ravel(); bb = m[:, None] - a; c = m[None, :] - a; d = n - a - bb - c         # a: e and t, bb: e not t, c: t not e, d: neither
        Rk = a * d / n; Sk = bb * c / n; Pk = (a + d) / n; Qk = (bb + c) / n; num += Rk; den += Sk; v1 += Pk * Rk; v2 += Pk * Sk + Qk * Rk; v3 += Qk * Sk; cnt += np.stack([a, bb, c, d])
        dth = P.d365.values[ix].astype(float); a1 = np.asarray(b.T @ dth).ravel(); n1 = m; b0 = dth.sum() - a1; n0 = n - n1                                                # MRT: Mantel-Haenszel risk ratio
        mn += a1 * n0 / n; md += b0 * n1 / n; mv += (n1 * n0 * (a1 + b0) - a1 * b0 * n) / n ** 2; mc += np.stack([a1, n1 - a1, b0, n0 - b0])
    with np.errstate(all="ignore"):
        lor = np.log(num / den); se = np.sqrt(v1 / (2 * num ** 2) + v2 / (2 * num * den) + v3 / (2 * den ** 2)); ok = (cnt.min(0) >= MIN_N) & ~same & np.isfinite(lor) & np.isfinite(se)
        lrr = np.log(mn / md); mse = np.sqrt(mv / (mn * md)); mok = (mc.min(0) >= MIN_N) & np.isfinite(lrr) & np.isfinite(mse)
    tried["COM"] += int((~same).sum()); released["COM"] += int(ok.sum()); tried["MRT"] += K; released["MRT"] += int(mok.sum())
    for i, j in zip(*np.where(ok)): G["COM"][nodes[i]].setdefault(nodes[j], {})[fname] = [round(float(lor[i, j]), 4), round(float(se[i, j]), 4)]
    for i in np.where(mok)[0]: G["MRT"][nodes[i]].setdefault("death_1y", {})[fname] = [round(float(lrr[i]), 4), round(float(mse[i]), 4)]
    # ---------------- CRS: adults with a later encounter
    selr = sel & (P.ret.values == 1); num = np.zeros((K, K)); den = np.zeros((K, K)); var = np.zeros((K, K)); cnt = np.zeros((2, K, K)); cmin = np.full((K, K), np.inf)
    for s in range(12):
        ix = np.where(selr & (P.stratum.values == s))[0]
        if len(ix) < 2: continue
        b = B[ix]; y = Y[ix]; r = R[ix]; fu = P.fu.values[ix]; bfu = b.multiply(fu[:, None]).tocsr()
        a1 = dense(b.T @ y); aall = np.asarray(y.sum(0)).ravel(); a0 = aall[None, :] - a1                                                                           # new diagnoses of t among exposed / unexposed
        T1 = np.asarray(bfu.sum(0)).ravel()[:, None] - dense(bfu.T @ b) - dense(b.T @ r)                                                                           # person-years at risk of t among the exposed
        Tall = fu.sum() - np.asarray(bfu.sum(0)).ravel() - np.asarray(r.sum(0)).ravel(); T0 = Tall[None, :] - T1; Tt = T1 + T0
        with np.errstate(all="ignore"): num += np.nan_to_num(a1 * T0 / Tt); den += np.nan_to_num(a0 * T1 / Tt); var += np.nan_to_num((a1 + a0) * T1 * T0 / Tt ** 2)
        cnt += np.stack([a1, a0])
    # exposed and unexposed people at risk who did NOT get the new diagnosis (for the release rule), over all strata
    bA = B[np.where(selr)[0]]; yA = Y[np.where(selr)[0]]; nexp = np.asarray(bA.sum(0)).ravel()[:, None] - dense(bA.T @ bA); nun = (bA.shape[0] - np.asarray(bA.sum(0)).ravel())[None, :] - nexp
    with np.errstate(all="ignore"): lrr = np.log(num / den); se = np.sqrt(var / (num * den)); ok = (cnt[0] >= MIN_N) & (cnt[1] >= MIN_N) & (nexp - cnt[0] >= MIN_N) & (nun - cnt[1] >= MIN_N) & ~same & np.isfinite(lrr) & np.isfinite(se)
    tried["CRS"] += int((~same).sum()); released["CRS"] += int(ok.sum())
    for i, j in zip(*np.where(ok)): G["CRS"][nodes[i]].setdefault(nodes[j], {})[fname] = [round(float(lrr[i, j]), 4), round(float(se[i, j]), 4)]
json.dump(G, open(OUT + "grid.json", "w")); os.chmod(OUT + "grid.json", 0o600)
print("nodes", K, "| cells tried / released over the three folds:", {k: (tried[k], released[k]) for k in tried})
for k in G:
    full = [(e, t, c) for e in G[k] for t, c in G[k][e].items() if len(c) == 3]; z = np.array([abs(c["D"][0]) / c["D"][1] for _, _, c in full]); l = np.array([c["D"][0] for _, _, c in full])
    h = np.array([(c["H1"][0] / c["H1"][1] ** 2 + c["H2"][0] / c["H2"][1] ** 2) / (1 / c["H1"][1] ** 2 + 1 / c["H2"][1] ** 2) for _, _, c in full])
    print(f"  {k}: cells with all three folds {len(full)} | |z| in D >= 4: {100 * (z >= 4).mean():.1f}% | log ratio in D: median {np.median(l):+.2f}, share > 0 {100 * (l > 0).mean():.1f}% | correlation of D with pooled H1+H2: {np.corrcoef(l, h)[0, 1]:.3f}")
