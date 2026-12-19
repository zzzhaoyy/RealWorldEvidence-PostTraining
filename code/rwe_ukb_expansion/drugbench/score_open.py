#!/usr/bin/env python3
"""Open evidence test (build_open.py): scores of every model, and each trained model minus the untrained one. Rules fixed before any run (see build_open.py).
  shortlist   parse the last 'HIGHEST:' and 'LOWEST:' lines -> numbers 1..16 (duplicates and numbers given on both lines are dropped). Score = share of
              (highest, lowest) pairs with HR_high > HR_low in the table. Unparsable (a line missing or empty) = 0.5. Also: overlap of HIGHEST with the true top four.
  recall      lines 'n. <name>: <reason>'. A name is matched to a registry endpoint by token overlap after a fixed normalisation (norm below): the endpoint with the
              highest Jaccard index, accepted at 0.6 or more (rule tightened after a 60-item smoke test of two models, before any full run). Per answer: named, matched,
              checkable (the endpoint has a cell for this exposure), mean percentile of the hazard ratio among the exposure's cells (random endpoint = 50),
              share of checkable names whose hazard ratio is reliably above 1 (lower 95% limit above 1). Answers without a checkable name are left out of the two means.
  explain     reason variant: the letter after the last 'ANSWER:' (no such line = wrong). direct variant: argmax of the three letter scores.
Intervals: 2,000 bootstrap resamples of exposure clusters, paired.
Usage: python score_open.py --base open_base7 --models open_joint7 ... [--tag 7b]  ->  out/open_score_<tag>.json / .md"""
import json, os, re, argparse, collections
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"
DS = H + "../downstream/"
def names():
    N = {k: v.strip(" ,") for k, v in (l.rstrip("\n").split("\t") for l in open(DS + "ext/finngen_r10/endpoints_selected.tsv"))}
    N.update({k: v.strip(" ,") for k, v in (l.rstrip("\n").split("\t") for l in open(DS + "ext/finngen_r10_drug/dx_added.tsv"))}); return N
STOP = set("of the and or other unspecified disease diseases disorder disorders not elsewhere classified in with without due to a an all strict wide definition definitions combined excluding whether nos type new onset risk increased development incident sah s".split())
SYN = [("heart attack", "myocardial infarction"), ("high blood pressure", "hypertension"), ("afib", "atrial fibrillation"), ("copd", "chronic obstructive pulmonary"), ("ckd", "chronic kidney"),
       ("t2dm", "type 2 diabetes"), ("t2d", "type 2 diabetes"), ("cancer", "malignant neoplasm"), ("carcinoma", "malignant neoplasm"), ("tumour", "neoplasm"), ("tumor", "neoplasm"), ("pneumoniae", "pneumonia"),
       ("renal", "kidney"), ("hepatic", "liver"), ("cardiac", "heart"), ("cerebrovascular accident", "stroke"), ("tia", "transient ischemic attack"), ("gerd", "gastro esophageal reflux"),
       ("dvt", "venous thromboembolism"), ("deep vein thrombosis", "venous thromboembolism"), ("bph", "hyperplasia prostate"), ("osteoarthritis of the knee", "gonarthrosis"), ("knee osteoarthritis", "gonarthrosis"),
       ("hip osteoarthritis", "coxarthrosis"), ("osteoarthritis of the hip", "coxarthrosis"), ("gallstones", "cholelithiasis"), ("kidney stones", "calculus kidney ureter"), ("high cholesterol", "hypercholesterolemia"), ("coronary artery disease", "coronary atherosclerosis"), ("coronary heart disease", "ischemic heart"), ("acute kidney injury", "acute kidney failure"),
       ("hip fracture", "fracture femur"), ("congestive heart failure", "heart failure")]
def norm(s):
    s = s.lower(); s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", s)
    for a, b in (("haem", "hem"), ("aemia", "emia"), ("oedema", "edema"), ("oesophag", "esophag"), ("ischaemic", "ischemic"), ("paed", "ped"), ("hypercholesterolaemia", "hypercholesterolemia"), ("lipidaemia", "lipidemia")): s = s.replace(a, b)
    s = " " + re.sub(r"[^a-z0-9 ]+", " ", s) + " "
    for a, b in SYN: s = s.replace(" " + a + " ", " " + b + " ")
    t = [w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "is", "us")) else w for w in s.split()]
    return frozenset(w for w in t if w not in STOP)
def matcher(N):
    V = {c: norm(n) for c, n in N.items()}
    def m(name):
        a = norm(name)
        if not a: return None
        best = None
        for c, b in V.items():
            if not b: continue
            j = len(a & b) / len(a | b)
            if j >= 0.6:
                k = (j, -len(N[c]), c)
                if best is None or k > best[0]: best = (k, c)
        return best[1] if best else None
    return m
def parse_lines(text, key):
    L = [l for l in text.splitlines() if re.match(rf"^\W*{key}\b", l.strip(), re.I)]
    if not L: return None
    out = []
    for v in re.findall(r"\d+", L[-1].split(":", 1)[-1] if ":" in L[-1] else L[-1]):
        if 1 <= int(v) <= 16 and int(v) not in out: out.append(int(v))
    return out
def s_shortlist(x, text):
    hi, lo = parse_lines(text, "HIGHEST"), parse_lines(text, "LOWEST")
    if not hi or not lo: return dict(score=0.5, valid=False)
    both = set(hi) & set(lo); hi = [i for i in hi if i not in both]; lo = [i for i in lo if i not in both]
    if not hi or not lo: return dict(score=0.5, valid=False)
    h = x["meta"]["loghr"]; pairs = [(a, b) for a in hi for b in lo]; top = set(np.argsort(h)[-4:] + 1)
    return dict(score=float(np.mean([h[a - 1] > h[b - 1] for a, b in pairs])), valid=True, top4=len(set(hi[:4]) & top) / 4.0)
def s_recall(x, text, M):
    cells = x["meta"]["cells"]; allh = np.array([c[0] for c in cells.values()]); nm = []
    for l in text.splitlines():
        m = re.match(r"^\s*\d+[.)]\s*(.+)$", l)
        if m: nm.append(re.split(r":| - | — | – ", m.group(1), 1)[0].strip(" *_`"))
    nm = nm[:5]; mt = [M(n) for n in nm]; ck = [c for c in mt if c in cells]
    d = dict(named=len(nm), matched=sum(c is not None for c in mt), checkable=len(ck), names=nm, codes=mt)
    if ck: d["pct"] = float(np.mean([(allh < cells[c][0]).mean() + 0.5 * (allh == cells[c][0]).mean() for c in ck])); d["above1"] = float(np.mean([cells[c][0] - 1.96 * cells[c][1] > 0 for c in ck]))
    return d
def s_explain(x, r):
    if x["mode"] == "letter": return dict(score=float(r["pred"] == x["gold"]), valid=True, pick=r["pred"])
    m = re.findall(r"ANSWER\s*[:：]?\s*\**\s*\(?([ABC])\b", r.get("text", ""), re.I)
    return dict(score=float(bool(m) and "ABC".index(m[-1].upper()) == x["gold"]), valid=bool(m), pick="ABC".index(m[-1].upper()) if m else -1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--models", nargs="*", default=[]); ap.add_argument("--tag", default="7b"); ap.add_argument("--boot", type=int, default=2000); a = ap.parse_args()
    S = json.load(open(H + "suite_open.json")); M = matcher(names()); nm = [a.base] + a.models; R = {n: json.load(open(H + f"out/{n}.json"))["res"] for n in nm}; rng = np.random.default_rng(20261217)
    for n in nm: assert all(x["id"] in R[n] for x in S), n
    D = {n: {} for n in nm}
    for n in nm:
        for x in S:
            r = R[n][x["id"]]; t = x["task"].split("/")[0]
            D[n][x["id"]] = s_shortlist(x, r["text"]) if t == "shortlist" else s_recall(x, r["text"], M) if t == "recall" else s_explain(x, r)
    def cl_boot(ids, f):                 # f(model, ids, weights) -> statistic; clusters = exposures
        cl = collections.defaultdict(list)
        for i, x in enumerate(ids): cl[x["meta"]["cluster"]].append(i)
        C = list(cl.values()); out = []
        for _ in range(a.boot):
            w = np.zeros(len(ids))
            for j in rng.integers(0, len(C), len(C)): w[C[j]] += 1
            out.append([f(n, ids, w) for n in nm])
        return np.array(out)
    def wmean(key):
        def f(n, ids, w):
            v = np.array([D[n][x["id"]].get(key, np.nan) for x in ids], float); ok = ~np.isnan(v) & (w > 0)
            return float((v[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else np.nan
        return f
    def wshare(num, den):
        def f(n, ids, w):
            a_ = np.array([D[n][x["id"]][num] for x in ids], float); b_ = np.array([D[n][x["id"]][den] for x in ids], float); return float((a_ * w).sum() / max((b_ * w).sum(), 1e-9))
        return f
    rows = []
    def row(label, ids, f, chance, kind):
        one = np.ones(len(ids)); est = [f(n, ids, one) for n in nm]; B = cl_boot(ids, f); r = dict(metric=label, kind=kind, n=len(ids), chance=chance)
        for i, n in enumerate(nm):
            r[n] = est[i]
            if i: d = B[:, i] - B[:, 0]; d = d[~np.isnan(d)]; r["d_" + n] = dict(diff=est[i] - est[0], lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
        rows.append(r)
    for kind in ("medication", "diagnosis", "all"):
        sel = lambda t: [x for x in S if x["task"] == t and (kind == "all" or x["meta"]["kind"] == kind)]
        for v in ("reason", "direct"):
            row(f"shortlist/{v}: pairs ordered as in the table", sel(f"shortlist/{v}"), wmean("score"), 0.5, kind); row(f"shortlist/{v}: answer parsed", sel(f"shortlist/{v}"), wmean("valid"), None, kind)
            row(f"shortlist/{v}: overlap with the true top four", sel(f"shortlist/{v}"), wmean("top4"), 0.25, kind)
            row(f"explain/{v}: accuracy", sel(f"explain/{v}"), wmean("score"), 0.5, kind); row(f"explain/{v}: answers 'no clear difference'", sel(f"explain/{v}"), lambda n, ids, w: float((np.array([D[n][x["id"]]["pick"] == 2 for x in ids]) * w).sum() / w.sum()), None, kind)
        rc = sel("recall")
        row("recall: named diagnoses that can be checked", rc, wshare("checkable", "named"), None, kind); row("recall: named diagnoses matched to a registry endpoint", rc, wshare("matched", "named"), None, kind)
        row("recall: hazard-ratio percentile of checkable names", rc, wmean("pct"), 0.5, kind); row("recall: checkable names with hazard ratio reliably above 1", rc, wmean("above1"), None, kind)
    json.dump(dict(base=a.base, models=a.models, rows=rows), open(H + f"out/open_score_{a.tag}.json", "w"), indent=1)
    W = [f"# open evidence test, {a.tag} (0 to 100; difference = trained minus untrained, 95% interval over exposures)\n", "| exposures | metric | n | chance | " + " | ".join(nm) + " | " + " | ".join(f"{n} - base" for n in a.models) + " |", "|" + "---|" * (4 + len(nm) + len(a.models))]
    for r in rows:
        W.append(f"| {r['kind']} | {r['metric']} | {r['n']} | {'' if r['chance'] is None else 100 * r['chance']:} | " + " | ".join(f"{100 * r[n]:.1f}" for n in nm) + " | " + " | ".join(f"{100 * r['d_' + n]['diff']:+.1f} [{100 * r['d_' + n]['lo']:+.1f}, {100 * r['d_' + n]['hi']:+.1f}]" for n in a.models) + " |")
    open(H + f"out/open_score_{a.tag}.md", "w").write("\n".join(W) + "\n"); print("\n".join(W))
