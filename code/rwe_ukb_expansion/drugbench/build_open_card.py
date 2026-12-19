#!/usr/bin/env python3
"""Third-party open-ended drug questions with a checkable key fact: the free-text part of CARDBiomedBench (public test split, templates on drugs).
The benchmark grades free text with its own LLM judge. Here a question is kept only when its reference answer follows a fixed sentence pattern from which the
key fact can be read by a rule, and an answer scores by containing that fact (whole words, case ignored; lists score by the share of reference entries named).
Templates kept (150 questions each, seed 0):
  target gene of a drug (Q17, at most 3 genes) / target gene of a drug in a named disease (Q6, at most 3 genes) / drugs that target a gene (Q4, at most 5 drugs)
  year of first FDA approval (Q15) / highest clinical trial phase (Q63) / action type of a drug (Q14)
This is recall of drug facts (targets, approval, phase), not cohort evidence. Fixed before any run; my expectation: no change after post-training.
Build: python build_open_card.py            -> suite_opencard.json
Score: python build_open_card.py --score --base NAME --models NAME ...   -> out/opencard_score_<tag>.md"""
import json, os, re, sys, random, argparse, collections
H = os.path.dirname(os.path.abspath(__file__)) + "/"
ROM = {"1": "I", "2": "II", "3": "III", "4": "IV"}
def split_list(s): return [x.strip(" .") for x in re.split(r",\s*and\s+|,\s*|\s+and\s+", s.strip(" .")) if x.strip(" .")]
def keys(t, ans):
    a = str(ans).strip()
    if t in ("Q17", "Q6"):
        m = re.search(r"targets the gene ([A-Za-z0-9\-]+)\.$", a) or re.search(r"targets \d+ genes: (.+)\.$", a)
        if not m: return None
        k = split_list(m.group(1)); return k if 1 <= len(k) <= 3 and all(re.fullmatch(r"[A-Z0-9\-]{2,12}", x) for x in k) else None
    if t == "Q4":
        m = re.search(r"The drugs? that targets? \S+ (?:is|are) (.+)\.$", a)
        if not m: return None
        k = split_list(m.group(1)); return k if 1 <= len(k) <= 5 else None
    if t == "Q15":
        m = re.search(r"first FDA approved for use in ((?:19|20)\d\d)\.$", a); return [m.group(1)] if m else None
    if t == "Q63":
        m = re.search(r"reached phase ([1-4])(?:\.0)? clinical trials", a); return ["phase " + m.group(1)] if m else None
    if t == "Q14":
        m = re.search(r"The drug .+ is an? ([a-z ,\-]+)\.$", a); return split_list(m.group(1)) if m else None
def hit(key, text):
    t = text.lower()
    if key.startswith("phase "): n = key[6:]; return bool(re.search(rf"phase\s*({n}|{ROM[n].lower()})\b", t))
    return bool(re.search(r"(?<![a-z0-9])" + re.escape(key.lower()) + r"(?![a-z0-9])", t))
NAMES = dict(Q17="target gene of a drug", Q6="target gene of a drug in a named disease", Q4="drugs that target a gene", Q15="year of first FDA approval", Q63="highest clinical trial phase", Q14="action type of a drug")
if "--score" not in sys.argv:
    import pandas as pd
    d = pd.read_csv(H + "raw/cardbiomed/data/test.csv"); S = []; rng = random.Random(0); info = {}
    for t in NAMES:
        L = [(r, keys(t, r.answer)) for r in d[d.template_uuid == t].itertuples()]; ok = [(r, k) for r, k in L if k]; info[t] = dict(questions=len(L), pattern_ok=len(ok)); ok = rng.sample(ok, min(150, len(ok)))
        for r, k in ok:
            S.append(dict(id=f"OpenCARD|{t}|{r.uuid}", bench="CARDBiomedBench free text (key fact)", task=NAMES[t], mode="gen", user=r.question + "\n\nAnswer in one or two sentences.", labels=None, gold=k, scorer="key_fact", meta=dict(template=t, reference=str(r.answer)), max_new=72))
    json.dump(S, open(H + "suite_opencard.json", "w")); print(len(S), info)
    for t in NAMES: x = [y for y in S if y["meta"]["template"] == t][0]; print(f"  {t}: {x['user'][:110]!r} -> keys {x['gold']}")
else:
    import numpy as np
    ap = argparse.ArgumentParser(); ap.add_argument("--score", action="store_true"); ap.add_argument("--base", required=True); ap.add_argument("--models", nargs="*", default=[]); ap.add_argument("--tag", default="7b"); a = ap.parse_args()
    S = json.load(open(H + "suite_opencard.json")); nm = [a.base] + a.models; R = {n: json.load(open(H + f"out/{n}.json"))["res"] for n in nm}; rng = np.random.default_rng(20261217)
    SC = {n: np.array([np.mean([hit(k, R[n][x["id"]]["text"]) for k in x["gold"]]) for x in S]) for n in nm}; T = collections.defaultdict(list)
    for i, x in enumerate(S): T[x["task"]].append(i)
    W = [f"# CARDBiomedBench free text, key fact named (0 to 100), {a.tag}\n", "| question type | n | " + " | ".join(nm) + " | " + " | ".join(f"{n} - base" for n in a.models) + " |", "|" + "---|" * (2 + len(nm) + len(a.models))]; out = {}
    for t, ix in list(T.items()) + [("ALL (mean over types)", None)]:
        if ix is None: est = {n: float(np.mean([SC[n][i].mean() for i in T.values()])) for n in nm}; B = np.array([[np.mean([SC[n][rng.choice(i, len(i))].mean() - 0 for i in T.values()]) for n in nm] for _ in range(1)]); ci = {}
        else: est = {n: float(SC[n][ix].mean()) for n in nm}
        row = f"| {t} | {len(ix) if ix else len(S)} | " + " | ".join(f"{100 * est[n]:.1f}" for n in nm) + " | "; d = []
        for n in a.models:
            if ix is None: bs = [np.mean([(SC[n] - SC[a.base])[rng.choice(i, len(i))].mean() for i in T.values()]) for _ in range(2000)]
            else: bs = [(SC[n] - SC[a.base])[rng.choice(ix, len(ix))].mean() for _ in range(2000)]
            d.append(f"{100 * (est[n] - est[a.base]):+.1f} [{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}]")
        W.append(row + " | ".join(d) + " |"); out[t] = est
    json.dump(out, open(H + f"out/opencard_score_{a.tag}.json", "w"), indent=1); open(H + f"out/opencard_score_{a.tag}.md", "w").write("\n".join(W) + "\n"); print("\n".join(W))
