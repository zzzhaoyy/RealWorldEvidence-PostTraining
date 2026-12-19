#!/usr/bin/env python3
"""Multi-hop cohort chains: scores of the runs named in out/mh_prereg.json (written before any run; mh12_prereg.py).
Reads multihop/suite_mh.json and the answers drugbench/out/mhL_<run>.json (letters) and mhG_<run>.json (free text). A run that is missing or incomplete is skipped and listed.

Per cohort (UK Biobank held-out starts, FinnGen) and hop count:
  chain      accuracy of the chain asked directly (four letters; random 25, entity-blind rule 50 by construction, shortcut rule from the item)
  know       the same chains with the start hidden behind a knowledge clue
  hop k      accuracy of step k asked alone with the TRUE start of that step named
  composed   the model's own single-step answers chained by rule: its step-1 answer picks which step-2 item is read, and so on; right if the last answer is the chain's answer
  path       what the direct answer implies. Every member of the first panel leads to its own answer, so a direct answer names a first bridge:
             the true one (= chain accuracy), the TYPICAL one (the entity-blind choice), the third member, or the fourth option that no path leads to
  open       free text: reply format kept; first bridge named correctly; answer matched to a cohort candidate (fixed name rules below); for matched answers the
             percentile of the named entity among all candidates of the TRUE last bridge (50 = a random candidate) and whether it is among the top three
Intervals: start clusters resampled, 2,000 draws; differences are paired by item.
Usage: python mh20_score.py [--runs base7,pool7,perm7,alld7,joint7] [--base base7]  ->  out/mh_score.json, out/mh_score.md"""
import argparse, collections, json, os, re, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; B = os.path.dirname(H.rstrip("/")) + "/"; DB = B + "drugbench/out/"; DS = B + "downstream/"
ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="base7,pool7,perm7,alld7,joint7"); ap.add_argument("--base", default="base7"); ap.add_argument("--outdir", default=H + "out/"); ap.add_argument("--resdir", default=DB); a = ap.parse_args()
S = json.load(open(H + "suite_mh.json")); BY = {x["id"]: x for x in S}; LET = "ABCDEFGHIJ"; rng = np.random.default_rng(0)
# ---------------------------------------------------------------- name rules for free text (fixed before any run)
src = open(B + "drugbench/score_open.py").read(); ns = {"re": re}; exec(src[src.index("STOP = set("):src.index("def parse_lines")], ns); fin_norm = ns["norm"]
src = open(DS + "b10_bench_overlap.py").read(); nb = {"re": re}; exec(src[src.index("A = lambda"):src.index("ENT = {T2")], nb); ALIAS, rx = nb["ALIAS"], nb["rx"]
_rx = {}
def ukb_match(text, cands):
    """the candidate a free-text name refers to: the variable name itself, else the candidates whose alias the text contains (the one sharing most words wins)"""
    t = text.strip().strip(".").lower(); u = re.sub(r"[^a-z0-9]+", "_", t).strip("_")
    if u in cands: return u
    hit = []
    for c in cands:
        base = c[:-8] if c.endswith("_pslope6") else c
        if base not in ALIAS: continue
        if c not in _rx: _rx[c] = rx(ALIAS[base])
        if _rx[c](text): hit.append(c)
    if not hit: return None
    w = set(u.split("_")); return max(sorted(hit), key=lambda c: len(w & set(c.split("_"))) / len(w | set(c.split("_"))))
def fin_match(text, cands, names):
    a = fin_norm(text); best = None
    if not a: return None
    for c in cands:
        b = fin_norm(names[c])
        if not b: continue
        j = len(a & b) / len(a | b)
        if j >= 0.6 and (best is None or (j, c) > best): best = (j, c)
    return best[1] if best else None
FIN_NAMES = {}
for f in (DS + "ext/finngen_r10/endpoints_selected.tsv", DS + "ext/finngen_r10_drug/dx_added.tsv"):
    FIN_NAMES.update({k: v.strip(" ,") for k, v in (l.rstrip("\n").split("\t") for l in open(f))})
def line(text, key):
    L = [l for l in text.splitlines() if re.match(rf"^\W*{key}\s*:", l.strip(), re.I)]; return L[-1].split(":", 1)[1].strip() if L else None
# ---------------------------------------------------------------- answers
def load(run):
    out = {}; miss = []
    for pre, mode in (("mhL_", "letter"), ("mhG_", "gen")):
        f = a.resdir + pre + run + ".json"; need = [x["id"] for x in S if x["mode"] == mode]
        if not os.path.exists(f): miss.append(f"{pre}{run}: no file"); continue
        r = json.load(open(f))["res"]; got = [i for i in need if i in r]
        if len(got) < len(need): miss.append(f"{pre}{run}: {len(got)} of {len(need)} answers"); continue
        out[mode] = r
    return out, miss
CH = [x for x in S if x["meta"]["form"] == "chain"]
HOP = collections.defaultdict(dict)                      # chain id -> (hop, src) -> item
for x in S:
    if x["meta"]["form"] == "hop": HOP[x["meta"]["chain"]][(x["meta"]["hop"], x["meta"]["src"])] = x
# 'know' items whose clue names a training entity are left out (found by the leak check after the build: the clue of gout names allopurinol, a training drug class; 10 items)
_T2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json")); _tr = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(v["entity"]) for v in _T2.values() if v["split"] == "train") + r")(?![A-Za-z0-9_])")
KNOW = {x["meta"]["chain"]: x for x in S if x["meta"]["form"] == "know" and not (x["meta"]["cohort"] == "ukb" and _tr.search(x["user"]))}; OPEN = {x["meta"]["chain"]: x for x in S if x["meta"]["form"] == "open"}
def per_chain(R):
    """one row of 0/1 (or nan) measures per chain"""
    out = {}
    L = R.get("letter"); G = R.get("gen")
    for x in CH:
        m = x["meta"]; cid = m["chain"]; row = {}
        if L:
            p = L[x["id"]]["pred"]; row["chain"] = float(p == x["gold"]); row["shortcut"] = float(m["shortcut"] == x["gold"]); row["blind"] = float(m["blind"] == x["gold"])
            if cid in KNOW: row["know"] = float(L[KNOW[cid]["id"]]["pred"] == KNOW[cid]["gold"])
            path = [m["start"]] + m["bridges"]; own = m["start"]
            for i in range(m["hops"]):
                it = HOP[cid][(i, path[i])]; row[f"hop{i + 1}"] = float(L[it["id"]]["pred"] == it["gold"])
                it = HOP[cid][(i, own)]; own = it["meta"]["choices"][L[it["id"]]["pred"]]
            row["composed"] = float(own == m["gold_name"]); chosen = m["opts"][p]; row["self_consistent"] = float(own == chosen)
            first = [b for b in m["panels"][0] if (m["alts"][-1][m["alts"][0][b]] if m["hops"] == 3 else m["alts"][0][b]) == chosen]
            row["path_typical"] = float(bool(first) and first[0] == m["typical"]); row["path_none"] = float(not first)
            row["path_third"] = float(bool(first) and first[0] not in (m["bridges"][0], m["typical"]))
        if G and cid in OPEN:
            o = OPEN[cid]; t = G[o["id"]]["text"]; steps = [line(t, f"Step {i + 1}") for i in range(m["hops"] - 1)]; ans = line(t, "Answer"); row["open_format"] = float(ans is not None and all(s is not None for s in steps))
            match = (lambda s, c: ukb_match(s, c)) if m["cohort"] == "ukb" else (lambda s, c: fin_match(s, c, FIN_NAMES))
            b1 = match(steps[0], m["panels"][0]) if steps and steps[0] else None; row["open_bridge1"] = float(b1 == m["bridges"][0])
            U = o["meta"]["universe"][m["bridges"][-1]]; hit = match(ans, U) if ans else None; row["open_checkable"] = float(hit is not None)
            row["open_top3"] = float(hit in U[:3]); row["open_pct"] = (100 * (1 - U.index(hit) / (len(U) - 1))) if hit else np.nan
        out[cid] = row
    return out
CL = {x["meta"]["chain"]: x["meta"]["cluster"] for x in CH}; META = {x["meta"]["chain"]: x["meta"] for x in CH}
def boot(ids, v, w=None):
    """mean and interval over start clusters of v (dict id -> value, nan skipped)"""
    ids = [i for i in ids if i in v and not np.isnan(v[i])]
    if not ids: return None
    cl = sorted({CL[i] for i in ids}); ix = {c: k for k, c in enumerate(cl)}; g = np.array([ix[CL[i]] for i in ids]); y = np.array([v[i] for i in ids]); s = np.bincount(g, weights=y, minlength=len(cl)); n = np.bincount(g, minlength=len(cl))
    d = rng.integers(0, len(cl), (2000, len(cl))); bs = s[d].sum(1) / n[d].sum(1); return [round(100 * y.mean() if max(y) <= 1 else y.mean(), 1), round(float(np.percentile(bs, 2.5)) * (100 if max(y) <= 1 else 1), 1), round(float(np.percentile(bs, 97.5)) * (100 if max(y) <= 1 else 1), 1), len(ids)]
runs = a.runs.split(","); PC = {}; missing = []
for r in runs:
    R, miss = load(r); missing += miss
    if R: PC[r] = per_chain(R)
if not PC: print("no finished run:", missing); raise SystemExit
KEYS = ["chain", "know", "hop1", "hop2", "hop3", "composed", "self_consistent", "path_typical", "path_third", "path_none", "open_format", "open_bridge1", "open_checkable", "open_top3", "open_pct"]
GROUPS = []
for coh in ("ukb", "fin"):
    for nh in (2, 3):
        ids = [c for c, m in META.items() if m["cohort"] == coh and m["hops"] == nh]
        if not ids: continue
        GROUPS.append((f"{coh} {nh}-hop", ids))
        GROUPS.append((f"{coh} {nh}-hop | first bridge typical", [c for c in ids if META[c]["typical"] == META[c]["bridges"][0]])); GROUPS.append((f"{coh} {nh}-hop | first bridge not typical", [c for c in ids if META[c]["typical"] != META[c]["bridges"][0]]))
        for u in sorted({META[c]["use"] for c in ids}): GROUPS.append((f"{coh} {nh}-hop | {u}", [c for c in ids if META[c]["use"] == u]))
OUT = dict(missing=missing, runs=list(PC), groups={}); md = ["# Multi-hop cohort chains", "", "Missing or incomplete: " + ("; ".join(missing) or "none"), ""]
for name, ids in GROUPS:
    g = OUT["groups"][name] = dict(n=len(ids), refs={}, runs={}, diff={}); first = next(iter(PC.values()))
    for k in ("shortcut", "blind"):
        if any(k in first[i] for i in ids): g["refs"][k] = boot(ids, {i: first[i][k] for i in ids if k in first[i]})
    for r, pc in PC.items():
        g["runs"][r] = {k: boot(ids, {i: pc[i][k] for i in ids if k in pc[i]}) for k in KEYS}
        if r != a.base and a.base in PC:
            pb = PC[a.base]; g["diff"][r] = {}
            for k in KEYS:
                d = {i: pc[i][k] - pb[i][k] for i in ids if k in pc[i] and k in pb[i] and not (np.isnan(pc[i][k]) or np.isnan(pb[i][k]))}
                if d:
                    cl = sorted({CL[i] for i in d}); ix = {c: j for j, c in enumerate(cl)}; gi = np.array([ix[CL[i]] for i in d]); y = np.array(list(d.values())); sc = 100 if k != "open_pct" else 1
                    s_ = np.bincount(gi, weights=y, minlength=len(cl)); n_ = np.bincount(gi, minlength=len(cl)); dr = rng.integers(0, len(cl), (2000, len(cl))); bs = s_[dr].sum(1) / np.maximum(n_[dr].sum(1), 1)
                    g["diff"][r][k] = [round(sc * y.mean(), 1), round(sc * float(np.percentile(bs, 2.5)), 1), round(sc * float(np.percentile(bs, 97.5)), 1), len(d)]
    md += [f"## {name} ({len(ids)} chains)", "", "random letter 25 | " + " | ".join(f"{k} rule {v[0]}" for k, v in g["refs"].items() if v), "", "| run | " + " | ".join(KEYS) + " |", "|---|" + "---|" * len(KEYS)]
    for r in PC: md.append(f"| {r} | " + " | ".join((f"{g['runs'][r][k][0]}" if g["runs"][r][k] else "-") for k in KEYS) + " |")
    for r, dd in g["diff"].items(): md.append(f"| {r} minus {a.base} | " + " | ".join((f"{dd[k][0]:+.1f} [{dd[k][1]:+.1f}, {dd[k][2]:+.1f}]" if k in dd else "-") for k in KEYS) + " |")
    md.append("")
os.makedirs(a.outdir, exist_ok=True); json.dump(OUT, open(a.outdir + "mh_score.json", "w"), indent=1); open(a.outdir + "mh_score.md", "w").write("\n".join(md)); print("\n".join(md[:60]))
