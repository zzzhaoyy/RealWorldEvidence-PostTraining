#!/usr/bin/env python3
"""Context questions (cx10_build.py): scores of the runs named in out/cx_prereg.json. Reads multihop/suite_cx.json and drugbench/out/cx_<run>.json.

  pair forms (pick3, cmp, size, evid; allpairs = the four pooled)   the same question inside the two groups of one grouping variable, with different verified answers.
           item = accuracy over the two questions (group-blind answers reach at most 50); pair = both right (group-blind 0);
           same = the model gives the same answer in both groups (it did not use the group); swapped = each group gets the other group's answer
  where    accuracy (the commonest answer is 50 by construction) and recall of each answer
  chains   accuracy of the chain asked directly; hop1 = step 1 alone (which group is stronger; 50 by balance); hop2 = step 2 alone with the TRUE group named;
           composed = the model's own step-1 answer selects which of its own inside-group answers is read; other = the direct answer is the answer of the
           OTHER group (an always-the-usual-group rule with a true second step scores 50)
  open     the chain in free text: reply format kept, group named correctly, answer right
Split by grouping-variable set (1 = variables that occur in training questions about other entities, 2 = variables no training question ever used).
Intervals: entity clusters resampled, 2,000 draws; differences are paired by unit (a pair, a where item or a chain).
Usage: python cx20_score.py [--runs base7,pool7,alld7,perm7] [--base base7] [--suite suite_px.json --prefix px]  ->  out/<prefix>_score.json, out/<prefix>_score.md\nThe same script scores the profile bank of cx11_profile_build.py (pair forms evid, cmp, pick3, size, mod)."""
import argparse, collections, json, os, re
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; B = os.path.dirname(H.rstrip("/")) + "/"
ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="base7,pool7,alld7,perm7"); ap.add_argument("--base", default="base7"); ap.add_argument("--outdir", default=H + "out/"); ap.add_argument("--resdir", default=B + "drugbench/out/"); ap.add_argument("--suite", default=H + "suite_cx.json"); ap.add_argument("--prefix", default="cx"); ap.add_argument("--train", default=""); a = ap.parse_args()
S = json.load(open(a.suite)); rng = np.random.default_rng(0); LET = "ABCD"
_src = open(H + "cx10_build.py").read(); _ns = {}; exec(_src[_src.index("GROUP = {"):_src.index("SET1 = (")], _ns); _G = _ns["GROUP"]          # the group names, as printed in the questions
PAIRF = ("pick3", "cmp", "size", "evid", "mod")
PICK = {(x["meta"]["pair"], x["meta"]["group"]): x for x in S if x["meta"]["form"] in PAIRF}; HOP = {x["meta"]["chain"]: x for x in S if x["meta"]["form"] == "hop"}
OPEN = {x["meta"]["chain"]: x for x in S if x["meta"]["form"] == "open"}
def line(text, key):
    L = [l for l in text.splitlines() if re.match(rf"^\W*{key}\s*:", l.strip(), re.I)]; return L[-1].split(":", 1)[1].strip() if L else None
def words(s): return set(re.findall(r"[a-z0-9]+", s.lower())) - {"people", "with", "the", "a", "of", "at", "baseline", "or", "who", "do", "in", "on"}
def which_group(text, g1, g2):
    """the group a free-text line names: the one whose distinguishing words it shares more (None on a tie)"""
    t = words(text); a1, a2 = words(g1) - words(g2), words(g2) - words(g1); s1, s2 = len(t & a1) / max(1, len(a1)), len(t & a2) / max(1, len(a2))
    if re.search(r"\b(not|without|non|no|below|lower|younger)\b", text.lower()) and not re.search(r"\b(not|without|non|no|below|lower|younger)\b", g1.lower()): s2 += 0.5
    return None if s1 == s2 else (0 if s1 > s2 else 1)
def rows(R):
    """unit id -> (meta, {measure: value}); a unit is a pair, a where item or a chain"""
    out = {}
    for x in S:
        m = x["meta"]; f = m["form"]
        if f in PAIRF and m["group"] == 0:
            y = PICK[(m["pair"], 1)]; p0, p1 = R[x["id"]]["pred"], R[y["id"]]["pred"]
            v_ = dict(item=(float(p0 == x["gold"]) + float(p1 == y["gold"])) / 2, pair=float(p0 == x["gold"] and p1 == y["gold"]), same=float(p0 == p1), swapped=float(p0 == y["gold"] and p1 == x["gold"]))
            r_ = {f"{f}_{k}": v for k, v in v_.items()}; r_.update({f"allpairs_{k}": v for k, v in v_.items()}); out["pair|" + m["pair"]] = (m, r_)
        elif f == "where":
            p = R[x["id"]]["pred"]; r = dict(where=float(p == x["gold"])); r[("where_both", "where_first", "where_second")[x["gold"]]] = float(p == x["gold"]); out["where|" + x["id"]] = (m, r)
        elif f.startswith("chain_"):
            p = R[x["id"]]["pred"]; h1 = R[HOP[m["chain"]]["id"]]["pred"]; pk = [PICK[(m["pair"], g)] for g in (0, 1)]; own = R[pk[h1]["id"]]["pred"]
            r = {f: float(p == x["gold"]), f + "_hop1": float(h1 == m["bridge"]), f + "_hop2": float(R[pk[m["bridge"]]["id"]]["pred"] == pk[m["bridge"]]["gold"]), f + "_composed": float(own == x["gold"]), f + "_other": float(m["names"][p] == m["other_name"])}
            if m["chain"] in OPEN and OPEN[m["chain"]]["id"] in R:
                t = R[OPEN[m["chain"]]["id"]].get("text", ""); g = line(t, "Group"); an = line(t, "Answer"); r["open_format"] = float(g is not None and an is not None)
                r["open_group"] = float(g is not None and which_group(g, *_G[m["mod"]]) == m["bridge"]); key = lambda z: re.sub(r"[^a-z0-9]+", " ", z.lower()).strip()
                hit = [n for n in m["names"] if an and (key(an) == key(n) or key(an).startswith(key(n)) or key(n).startswith(key(an)))] if an else []
                r["open_answer"] = float(len(hit) == 1 and hit[0] == m["gold_name"])
            out["chain|" + m["chain"]] = (m, r)
    return out
def boot(vals, cl):
    if not vals: return None
    y = np.array(vals); cs = sorted(set(cl)); ix = {c: k for k, c in enumerate(cs)}; g = np.array([ix[c] for c in cl]); s = np.bincount(g, weights=y, minlength=len(cs)); n = np.bincount(g, minlength=len(cs)); d = rng.integers(0, len(cs), (2000, len(cs)))
    bs = s[d].sum(1) / np.maximum(n[d].sum(1), 1); return [round(100 * y.mean(), 1), round(100 * float(np.percentile(bs, 2.5)), 1), round(100 * float(np.percentile(bs, 97.5)), 1), len(y)]
runs = a.runs.split(","); RW = {}; missing = []
for r in runs:
    f = a.resdir + f"{a.prefix}_{r}.json"
    if not os.path.exists(f): missing.append(f"{a.prefix}_{r}: no file"); continue
    R = json.load(open(f))["res"]; need = [x["id"] for x in S if x["mode"] == "letter"]
    if any(i not in R for i in need): missing.append(f"{a.prefix}_{r}: {sum(i in R for i in need)} of {len(need)} letter answers"); continue
    RW[r] = rows(R)
if not RW: print("no finished run:", missing); raise SystemExit
KEYS = [f"allpairs_{k}" for k in ("item", "pair", "same", "swapped")] + [f"{f}_{k}" for f in PAIRF for k in ("item", "pair", "same", "swapped")] + ["where", "where_both", "where_first", "where_second"] + [f"chain_{f}{k}" for f in ("cmp", "evid", "pick3") for k in ("", "_hop1", "_hop2", "_composed", "_other")] + ["open_format", "open_group", "open_answer"]
first = next(iter(RW.values())); KEYS = [k for k in KEYS if any(k in v for _, v in first.values())]; GR = [("all", lambda m: True), ("grouping variables seen in training (set 1)", lambda m: m["mod_set"] == 1), ("grouping variables never trained (set 2)", lambda m: m["mod_set"] == 2)]
# templates: the same pair-form question (form, family, grouping variable, targets) about TRAINING entities, and whether most of them have the answers of the held pair
def tmpl(p): q = p.split("|"); return "|".join(q[:1] + q[2:])
TRF = a.train or (H + ("suite_cx_train.json" if a.prefix == "cx" else "suite_px_train.json")); TCLS = {}
if os.path.exists(TRF):
    pat = collections.defaultdict(dict)
    for x in json.load(open(TRF)):
        if x["meta"]["form"] in PAIRF: pat[x["meta"]["pair"]][x["meta"]["group"]] = x["meta"]["gold_name"]
    seen = collections.defaultdict(collections.Counter)
    for p, v in pat.items():
        if len(v) == 2: seen[tmpl(p)][(v[0], v[1])] += 1
    for (p, g_), x in PICK.items():
        if g_ == 0: mine = (x["meta"]["gold_name"], PICK[(p, 1)]["meta"]["gold_name"]); c = seen.get(tmpl(p)); TCLS[p] = "absent" if not c else ("same" if c.most_common(1)[0][0] == mine else "other")
    GR += [(n_, (lambda m, k_=k_: "group" in m and TCLS.get(m.get("pair")) == k_)) for n_, k_ in (("pairs whose template has the same answers for most training entities", "same"), ("pairs whose template has other answers for most training entities", "other"), ("pairs whose template is not in training", "absent"))]
GR += [(u, (lambda m, u=u: m["use"] == u)) for u in sorted({m["use"] for m, _ in first.values()})]
OUT = dict(missing=missing, runs=list(RW), groups={}, references={}); md = [f"# Context questions (UK Biobank, held-out entities), suite {os.path.basename(a.suite)}", "", "Missing or incomplete: " + ("; ".join(missing) or "none"), ""]
REF = {}
for f_ in ("where", "chain_cmp", "chain_evid", "chain_pick3") + PAIRF:
    g_ = collections.Counter(x["gold"] for x in S if x["meta"]["form"] == f_)
    if g_: REF[f_] = dict(n=sum(g_.values()), commonest=round(100 * max(g_.values()) / sum(g_.values()), 1), random=round(100 / len(next(x for x in S if x["meta"]["form"] == f_)["labels"]), 1))
OUT["references"] = REF
md += ["References (one fixed answer for every question of a form, and a uniform random pick): " + "; ".join(f"{k} commonest {v['commonest']} random {v['random']} (n {v['n']})" for k, v in REF.items()), "Pair forms: an answer that ignores the group scores at most 50 on items and 0 on pairs.", ""]
for name, f in GR:
    ids = [u for u, (m, _) in first.items() if f(m)]; g = OUT["groups"][name] = dict(runs={}, diff={})
    for r, rw in RW.items():
        g["runs"][r] = {k: boot([rw[u][1][k] for u in ids if k in rw[u][1]], [rw[u][0]["cluster"] for u in ids if k in rw[u][1]]) for k in KEYS}
        if r != a.base and a.base in RW:
            rb = RW[a.base]; g["diff"][r] = {k: boot([rw[u][1][k] - rb[u][1][k] for u in ids if k in rw[u][1] and k in rb[u][1]], [rw[u][0]["cluster"] for u in ids if k in rw[u][1] and k in rb[u][1]]) for k in KEYS}
    cols = list(RW) + [f"{r} minus {a.base}" for r in g["diff"]]; md += [f"## {name}", "", "| measure | n | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for k in KEYS:
        if not any(g["runs"][r][k] for r in RW): continue
        n_ = next(g["runs"][r][k][3] for r in RW if g["runs"][r][k])
        md.append(f"| {k} | {n_} | " + " | ".join((f"{g['runs'][r][k][0]}" if g["runs"][r][k] else "-") for r in RW) + "".join(" | " + (f"{dd[k][0]:+.1f} [{dd[k][1]:+.1f}, {dd[k][2]:+.1f}]" if dd[k] else "-") for dd in g["diff"].values()) + " |")
    md.append("")
os.makedirs(a.outdir, exist_ok=True); json.dump(OUT, open(a.outdir + f"{a.prefix}_score.json", "w"), indent=1); open(a.outdir + f"{a.prefix}_score.md", "w").write("\n".join(md)); print("\n".join(md[:46]))
