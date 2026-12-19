#!/usr/bin/env python3
"""Shared logic of the offline table (no data access): from per-region estimates of every candidate to labels, plug-in probabilities, target-level priors and rewards.
Used by the All of Us step (11_rl_table.py); the UK Biobank table was built by r11_table2.py with the same rules."""
import math, json, hashlib, collections
import dv_spec as S
SHRINK = 3.0
def key(e): return hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest()
def pdec(d, se, scale, kap):
    m = S.MARGIN[scale]; sh = kap * se; tau = math.hypot(se, sh); thr = max(m, S.ZMIN * sh); c0 = m - 1.96 * sh
    return (1 - S.ncdf((thr - d) / tau)) + S.ncdf((-thr - d) / tau) + ((S.ncdf((c0 - d) / tau) - S.ncdf((-c0 - d) / tau)) if c0 > 0 else 0)
def brier(p, v): return sum((p[k] - (k == v)) ** 2 for k in range(3))
def build_table(cands, ents, est, N):
    """cands: [{pid, fam, target, claim}]; ents: {pid: {kind, entity, cluster, split}}; est: {fold: {key: {"x": [estimate, se] or None}}} for folds D, H1, H2; N: {fold: people}.
    A candidate needs an estimate in region D; a missing held-out estimate gives the label 'na'. Returns (table, family priors, counts)."""
    kap = {f: math.sqrt(N["D"] / N[f]) for f in ("H1", "H2")}; rows = collections.defaultdict(list); lab = collections.Counter(); nod = 0
    def get(fold, e):
        x = (est.get(fold, {}).get(key(e)) or {}).get("x"); return tuple(x) if x else None
    for c in cands:
        e = c["claim"]["E"]; d = get("D", e)
        if d is None or not (d[1] > 0): nod += 1; continue
        sc = S.scale_of(c["claim"]); x = dict(fam=c["fam"], target=c["target"], d=d[0], se=d[1])
        for i, fold in ((1, "H1"), (2, "H2")):
            h = get(fold, e); x[f"label{i}"] = S.verdict(c["claim"], {fold: [h]})[0] if h else "na"; x[f"p{i}"] = S.plug_in(d[0], d[1], sc, kap[fold]); x[f"dec{i}"] = pdec(d[0], d[1], sc, kap[fold]); lab[(fold, str(x[f"label{i}"]))] += 1
        rows[c["pid"]].append(x)
    fam_cnt = collections.defaultdict(lambda: [1.0, 1.0, 1.0]); tgt_cnt = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
    for pid, cs in rows.items():
        if ents[pid]["split"] != "train": continue
        for x in cs:
            if x["label1"] in (0, 1, 2): fam_cnt[x["fam"]][x["label1"]] += 1; tgt_cnt[(x["fam"], x["target"])][x["label1"]] += 1
    FAM = {f: [v / sum(n) for v in n] for f, n in fam_cnt.items()}
    def prior(fam, target, own=None):
        n = list(tgt_cnt.get((fam, target), [0.0, 0.0, 0.0]))
        if own in (0, 1, 2): n[own] -= 1
        b = FAM.get(fam, [1 / 3] * 3); t = sum(n); return [(n[k] + SHRINK * b[k]) / (t + SHRINK) for k in range(3)]
    T = {}
    for pid, cs in rows.items():
        for x in cs:
            pr = prior(x["fam"], x["target"], x["label1"] if ents[pid]["split"] == "train" else None); x["prior"] = [round(v, 4) for v in pr]
            for i in (1, 2):
                v, p = x[f"label{i}"], x[f"p{i}"]; x[f"r{i}"] = round(brier(pr, v) - brier(p, v), 4) if v in (0, 1, 2) else 0.0; x[f"s{i}"] = round(x[f"dec{i}"] * sum((a - b) ** 2 for a, b in zip(p, pr)), 4)
                x[f"p{i}"] = [round(a, 4) for a in p]; del x[f"dec{i}"]
        T[pid] = dict(ents[pid], cands=cs)
    stats = dict(candidates_with_region_D_estimate=sum(len(v) for v in rows.values()), without=nod, labels={f: {k[1]: n for k, n in lab.items() if k[0] == f} for f in ("H1", "H2")})
    return T, {f: [round(v, 3) for v in p] for f, p in FAM.items()}, stats
