#!/usr/bin/env python3
"""Population-specific transfer report (review memo 2026-12-08, item 2.5). Reads the d10_eval outputs of lanes J0-J5 (2026-12-10) on suite_popspec.json (t60_build_popspec.py).

Models (Qwen2.5-7B-Instruct + LoRA, 300 SFT steps):
  P_UKB  / P_AOU      the 2,142 training questions shared by the two banks, with the UK Biobank / All of Us answers (seeds 0, 1)
  P_UKB_shf / P_AOU_shf   the same rows, answers shuffled inside family x form (answer shares of that cohort kept, entity link broken; seed 0)
  sft                  the paper's main UKB model (runs/no_cpt_sft_seed{0,1}), ukb_only = kgx sft_none, base = no adapter
Test: shared TEST questions (unseen entities, identical text). On the questions where the two cohorts' verified answers differ, which answer does each model give?
Disagreement kinds: aou_none (All of Us 'no clear difference', UKB a direction), ukb_none (the reverse), opposite (opposite directions).
A model that only learnt its cohort's answer shares moves towards 'no clear difference' on every item: it gains on aou_none and loses on ukb_none. Following the cohort
item by item shows as a gain on all kinds, and as a gain over the shuffled-answer twin trained on the same answer shares.
Answers: option scores of both orders of the first two options added (d10_eval 'pred').
Intervals (2026-12-12, audit R02 / S1 / S2): related-entity clusters resampled with replacement, 2,000 draws. A question is weighted by the product of the
multiplicities of its DISTINCT clusters (meta.clusters: both endpoints of a two-entity question, a shared cluster counted once). Before this date only the first
entity's cluster was resampled, which made the intervals of two-entity questions too narrow.
Seeds: the reported interval follows the paper's stated rule, the answers of the training seeds are averaged and only clusters are resampled (conditional on the
fitted models). A second interval that also resamples the training seeds, independently per model, is stored beside it as "+seeds" (out key ci_seed / diffs_seed).
"both follow" averages over every combination of the two models' seeds, not over an arbitrary seed pairing.
Usage: python t61_popspec_report.py  ->  out/popspec_report.json"""
import json, collections, zlib
import numpy as np
B = "/path/to/workspace/rwe_ukb_expansion_20261130/downstream/"
S = json.load(open(B + "suite_popspec.json")); SX = {x["id"]: x for x in S}
MODELS = {"base": ["ps_base"], "P_UKB": ["ps_P_UKB_s0", "ps_P_UKB_s1"], "P_AOU": ["ps_P_AOU_s0", "ps_P_AOU_s1"], "P_UKB_shf": ["ps_P_UKB_shf_s0"], "P_AOU_shf": ["ps_P_AOU_shf_s0"],
          "sft": ["ps_sft_s0", "ps_sft_s1"], "ukb_only": ["ps_ukb_only"]}
UMODELS = {"P_UKB": ["psu_P_UKB_s0", "psu_P_UKB_s1"], "P_AOU": ["psu_P_AOU_s0", "psu_P_AOU_s1"], "P_UKB_shf": ["psu_P_UKB_shf_s0"], "P_AOU_shf": ["psu_P_AOU_shf_s0"]}
import os
for k in ("P_UKB_shf", "P_AOU_shf"):          # 2026-12-10: second training seed of the shuffled controls (lanes K0_a / K1_a), used once its evaluations exist
    if os.path.exists(B + f"out/ps_{k}_s1.json") and os.path.exists(B + f"out/psu_{k}_s1.json"): MODELS[k].append(f"ps_{k}_s1"); UMODELS[k].append(f"psu_{k}_s1")
ids = [x["id"] for x in S]; N = len(ids)
def load(name, idlist):
    d = json.load(open(B + "out/" + name + ".json")); m = dict(zip(d["ids"], d["pred"])); sc = {i: np.array(s0) + np.array(d["s1"][i]) if i in d["s1"] else np.array(s0) for i, s0 in zip(d["ids"], d["s0"])}
    return np.array([m[i] for i in idlist]), np.stack([sc[i] for i in idlist])
P = {k: [load(n, ids) for n in v] for k, v in MODELS.items()}
setn = np.array([x["set"] for x in S]); aou = np.array([x["gold"] for x in S]); ukb = np.array([x["meta"]["ukb_gold"] if x["meta"].get("ukb_gold") is not None else -1 for x in S])
inukb = np.array([x["set"].startswith("ps_") or bool(x["meta"].get("in_ukb")) for x in S]); ps = np.array([s.startswith("ps_") for s in setn])
kind = np.where(~ps | (ukb == aou), "agree", np.where(aou == 2, "aou_none", np.where(ukb == 2, "ukb_none", "opposite")))
CL = [x["meta"]["clusters"] for x in S]; assert all(1 <= len(c) <= 2 and len(set(c)) == len(c) for c in CL)
for x in S:          # the clusters must be those of BOTH endpoints
    m = x["meta"]; want = list(dict.fromkeys([str(m.get("cluster") or m["pid"])] + ([str(m.get("cluster_b") or m["pid_b"])] if m.get("pid_b") else [])))
    assert m["clusters"] == want and (m.get("pid_b") is not None) == x["set"].endswith("_cross"), x["id"]
cu = sorted({c for cs in CL for c in cs}); cx = {c: i for i, c in enumerate(cu)}; C = len(cu)
c1 = np.array([cx[cs[0]] for cs in CL]); c2 = np.array([cx[cs[1]] if len(cs) == 2 else -1 for cs in CL]); two = c2 >= 0
rng = np.random.default_rng(0); NB = 2000; Mc = np.stack([np.bincount(rng.integers(0, C, C), minlength=C) for _ in range(NB)]).astype(np.float32)
W = Mc[:, c1]; W[:, two] *= Mc[:, c2[two]]
Wf = np.vstack([np.ones((1, N), np.float32), W])
BOOT2 = {}
def stat(vals, mask, tag, key=None):
    """vals: one boolean/float array per seed; returns NB+1 values (row 0 = sample) of the SEED MEAN with clusters resampled (the paper's rule).
    With key, the version that also resamples the seeds (independently per model, by tag) is stored in BOOT2[key]."""
    den = Wf[:, mask].sum(1)
    V = np.stack([(Wf[:, mask] @ v[mask].astype(np.float32)) / np.where(den > 0, den, np.nan) for v in vals]) * 100
    if key is not None:
        if len(V) == 1: BOOT2[key] = V[0]
        else:
            sd = np.random.default_rng(zlib.crc32(tag.encode())).integers(0, len(V), (NB, len(V)))
            BOOT2[key] = np.concatenate([[V[:, 0].mean()], V[sd, np.arange(1, NB + 1)[:, None]].mean(1)])
    return V.mean(0)
def ci_(d): lo, hi = np.nanpercentile(d[1:], [2.5, 97.5]); return [round(float(d[0]), 2), round(float(lo), 2), round(float(hi), 2)]
OUT = dict(n_suite=N, clusters=C, two_cluster_questions=int(two.sum()), interval_rule="clusters of both endpoints resampled, seeds averaged; *_seed keys also resample seeds",
           counts={}, models={}, diffs={}, diffs_seed={}, both_follow={}, ukb_sets={})
SCOPES = {"dis": ps & (kind != "agree"), "aou_none": kind == "aou_none", "ukb_none": kind == "ukb_none", "opposite": kind == "opposite", "agree": ps & (kind == "agree"), "ps": ps,
          "aou1": ~ps, "aou1_shared": ~ps & inukb, "aou1_aouonly": ~ps & ~inukb}
for f in ("within", "cross", "sub"): SCOPES["dis_" + f] = ps & (kind != "agree") & (setn == "ps_" + f)
OUT["counts"] = {k: int(v.sum()) for k, v in SCOPES.items()}
OUT["kinds_by_form"] = {f: dict(collections.Counter(kind[setn == "ps_" + f])) for f in ("within", "cross", "sub")}
OUT["gold_shares"] = {sc: dict(aou=dict(collections.Counter(aou[SCOPES[sc]].tolist())), ukb=dict(collections.Counter(ukb[SCOPES[sc]].tolist()))) for sc in ("ps", "dis", "agree")}
BOOT = {}
for k, runs in P.items():
    OUT["models"][k] = {}
    for sc, m in SCOPES.items():
        fa = [p == aou for p, _ in runs]; fu = [p == ukb for p, _ in runs]; no = [p == 2 for p, _ in runs]
        BOOT[(k, sc, "aou")] = stat(fa, m, k + "|a", (k, sc, "aou")); BOOT[(k, sc, "ukb")] = stat(fu, m, k + "|u", (k, sc, "ukb"))
        lean = [np.clip(s[np.arange(N), np.clip(aou, 0, 2)] - s[np.arange(N), np.clip(ukb, 0, 2)], -20, 20) / 100 for _, s in runs]          # log-score of the All of Us answer minus the UKB answer (x100 by stat)
        BOOT[(k, sc, "lean")] = stat(lean, m, k + "|l", (k, sc, "lean"))
        OUT["models"][k][sc] = dict(n=int(m.sum()), says_aou=ci_(BOOT[(k, sc, "aou")]), says_ukb=ci_(BOOT[(k, sc, "ukb")]), says_none=round(float(np.mean([100 * x[m].mean() for x in no])), 2),
                                    lean=ci_(BOOT[(k, sc, "lean")]) if sc in ("dis", "aou_none", "ukb_none", "opposite") or sc.startswith("dis_") else None, seeds=len(runs))
PAIRS = [("P_AOU", "P_UKB"), ("P_AOU_shf", "P_UKB_shf"), ("P_AOU", "P_AOU_shf"), ("P_UKB", "P_UKB_shf"), ("P_AOU", "base"), ("P_UKB", "base"), ("P_AOU", "sft"), ("P_UKB", "sft"), ("sft", "base")]
for a, b in PAIRS:
    for sc in SCOPES:
        for key in ("aou", "ukb", "lean"):
            if key == "lean" and not (sc in ("dis", "aou_none", "ukb_none", "opposite") or sc.startswith("dis_")): continue
            OUT["diffs"][f"{a} - {b} | {sc} | {key}"] = ci_(BOOT[(a, sc, key)] - BOOT[(b, sc, key)]); OUT["diffs_seed"][f"{a} - {b} | {sc} | {key}"] = ci_(BOOT2[(a, sc, key)] - BOOT2[(b, sc, key)])
for sc in ("dis", "aou_none", "ukb_none", "opposite") + tuple("dis_" + f for f in ("within", "cross", "sub")):          # difference in differences: own-population following beyond answer shares
    for key in ("aou", "lean"):
        for BB, ok in ((BOOT, "diffs"), (BOOT2, "diffs_seed")):
            d = (BB[("P_AOU", sc, key)] - BB[("P_UKB", sc, key)]) - (BB[("P_AOU_shf", sc, key)] - BB[("P_UKB_shf", sc, key)]); OUT[ok][f"DD true-shf | {sc} | {key}"] = ci_(d)
# the two models disagree with each other and each gives its own cohort's answer
for tag, (a, b) in {"true": ("P_AOU", "P_UKB"), "shf": ("P_AOU_shf", "P_UKB_shf")}.items():
    for sc in ("dis", "aou_none", "ukb_none", "opposite"):
        m = SCOPES[sc]; vals = [(pa == aou) & (pb == ukb) for (pa, _) in P[a] for (pb, _) in P[b]]          # every seed combination
        OUT["both_follow"][f"{tag} | {sc}"] = dict(pct=ci_(stat(vals, m, tag + sc)), n=int(m.sum()), count_seed0=int(vals[0][m].sum()), seed_combinations=len(vals))
# UK Biobank test sets (full suite.json, gold = UKB): what the paired training costs on the population it did not train on
SU = {x["id"]: x for x in json.load(open(B + "suite.json"))}
for k, names in UMODELS.items():
    rows = []
    for n in names:
        d = json.load(open(B + "out/" + n + ".json")); g = np.array([SU[i]["gold"] for i in d["ids"]]); st = np.array([SU[i]["set"] for i in d["ids"]]); p = np.array(d["pred"])
        rows.append({s: 100 * float((p[st == s] == g[st == s]).mean()) for s in sorted(set(st))} | {"says_none": 100 * float((p == 2).mean()), "n": len(p)})
    OUT["ukb_sets"][k] = {s: float(np.mean([r[s] for r in rows])) for s in rows[0]}
json.dump(OUT, open(B + "out/popspec_report.json", "w"), indent=1)
print("counts", OUT["counts"]); print("kinds", OUT["kinds_by_form"])
for k in MODELS:
    print(f"{k:10s}", " ".join(f"{sc}: aou {OUT['models'][k][sc]['says_aou'][0]:5.1f} ukb {OUT['models'][k][sc]['says_ukb'][0]:5.1f} none {OUT['models'][k][sc]['says_none']:5.1f} |" for sc in ("dis", "aou_none", "ukb_none", "opposite", "agree")))
for k, v in OUT["diffs"].items():
    if any(s in k for s in ("| dis |", "aou_none", "ukb_none", "opposite", "| agree |", "aou1")) and k.split(" | ")[0] in ("P_AOU - P_UKB", "P_AOU_shf - P_UKB_shf", "DD true-shf", "P_AOU - P_AOU_shf", "P_UKB - P_UKB_shf"): print(f"  {k:50s} {v}")
for k, v in OUT["both_follow"].items(): print("  both follow own", k, v)
for k, v in OUT["ukb_sets"].items(): print("  UKB test", k, {a: round(b, 1) for a, b in v.items()})
