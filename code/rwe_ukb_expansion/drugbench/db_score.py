#!/usr/bin/env python3
"""Drug-discovery benchmark suite: scores of every model run with db_eval.py, and each trained model minus the untrained model.

PRE-SPECIFIED (written 2026-12-17 before any model was run on the suite)
  Unit         one benchmark = the mean over its tasks of the task score (each task counts once, whatever its size).
  Task score   letter items: accuracy. Generation items: the rule named in the item (FrontierDrugBench rules ported from its case_eval.py:
               option set exact, ranking = concordant pairs, top-k overlap, numeric = exp(-|error|/tolerance), binary forecast = P thresholded at 0.5;
               SafeDrug multi-select = exact set (ours; Jaccard reported next to it); TrialPanorama sample size = within 30% of the registered number (ours)).
               An answer that cannot be parsed scores 0 and is counted in the 'valid' share.
  Comparison   every post-trained model minus the untrained model of the same size, per benchmark, paired over the same items.
               Interval = 2.5 to 97.5 percentile of 2,000 bootstrap resamples of clusters (the trial where the item names one, else the item).
               p = two-sided bootstrap p, Holm-corrected over the benchmarks of one model.
  Control      the adapter trained on permuted answers (k_PERM_s40) shows what the answer format alone does. A gain counts as coming from cohort
               evidence only if the post-trained model beats the untrained model AND the permuted-answer model.
  Expectation  (mine, a guess) no third-party benchmark moves by more than 2 points in either direction, except yes/no and three-way tasks, which may
               move in either direction through a changed answer habit. The public FinnGen drug bank (scored separately) +5 to +15.
Also printed, not tested: balanced accuracy, macro-F1 and AUROC (two-label tasks with a named positive label), and the share of the most frequent answer.
Usage: python db_score.py --base base7 --models joint7 alld7 pool7 perm7 [--tag 7b]   ->  out/score_<tag>.json, out/score_<tag>.md"""
import json, os, re, math, argparse, collections
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"

# ---------------------------------------------------------------- parsers (FrontierDrugBench rules, ported)
FENCE = re.compile(r"^```(?:json|text)?\s*\n?([\s\S]*?)\s*```$", re.I)
def strip_fence(t): m = FENCE.match(str(t).strip()); return (m.group(1) if m else str(t)).strip()
def json_object(v):
    if isinstance(v, dict): return v
    t = strip_fence(v)
    if not t.startswith("{"): return None
    try: p = json.loads(t)
    except Exception:
        m = re.search(r"\{[\s\S]*\}", t)
        if not m: return None
        try: p = json.loads(m.group(0))
        except Exception: return None
    return p if isinstance(p, dict) else None
def json_array(v):
    if isinstance(v, (list, tuple)): return list(v)
    t = strip_fence(v); s = t.find("[")
    if s < 0: return None
    try: p = json.JSONDecoder().raw_decode(t, s)[0]
    except Exception: return None
    return p if isinstance(p, list) else None
def parse_letter(v, allowed):
    if v is None: return None
    if isinstance(v, dict):
        for k in ("answer", "letter", "choice", "label", "prediction"):
            if k in v:
                g = parse_letter(v[k], allowed)
                if g: return g
        return None
    t = str(v).strip()
    if not t: return None
    o = json_object(t)
    if o is not None:
        g = parse_letter(o, allowed)
        if g: return g
    if len(t) == 1 and t.upper() in allowed: return t.upper()
    m = re.search(r"(?i)(?:final\s+)?(?:answer|choice|option|label|答案|选项)\s*(?:is\s*|[=:：\-.\s]\s*)([A-Za-z])\b", t)
    if m and m.group(1).upper() in allowed: return m.group(1).upper()
    m = re.match(r"^[\s*_`>'\"\[(]*([A-Za-z])[)\].:：]", t)
    if m and m.group(1).upper() in allowed: return m.group(1).upper()
    h = [x.upper() for x in re.findall(r"\b([A-Z])\b", t) if x.upper() in allowed]
    return h[-1] if h else None
def parse_letters(v, allowed):
    if v is None: return None
    if isinstance(v, dict):
        for k in ("selected", "answers", "letters", "answer", "label"):
            if k in v:
                g = parse_letters(v[k], allowed)
                if g: return g
        return None
    if isinstance(v, (list, tuple, set)):
        out = set()
        for it in v:
            g = parse_letter(it, allowed)
            if not g: return None
            out.add(g)
        return sorted(out) or None
    t = strip_fence(v)
    if not t: return None
    o = json_object(t)
    if o is not None: return parse_letters(o, allowed)
    a = json_array(t)
    if a is not None: return parse_letters(a, allowed)
    L = []
    for tk in [x for x in re.split(r"[,\;\s/|&]+|and", t) if x]:
        tk = tk.strip(".()[]\"'")
        if len(tk) == 1 and tk.upper() in allowed: L.append(tk.upper())
        elif len(tk) > 1 and all(c.upper() in allowed for c in tk): L.extend(c.upper() for c in tk)
    return sorted(set(L)) or None
def parse_ids(v):
    if v is None: return None
    if isinstance(v, (list, tuple)): return [str(x).strip() for x in v if str(x).strip()]
    if isinstance(v, dict):
        for k in ("order", "ranking", "ranked", "answer", "prediction", "ids", "selected"):
            if k in v:
                g = parse_ids(v[k])
                if g: return g
        return None
    t = strip_fence(v)
    if not t: return None
    o = json_object(t)
    if o is not None: return parse_ids(o)
    a = json_array(t)
    if a is not None: return [str(x).strip() for x in a if str(x).strip()]
    return [x.strip() for x in re.split(r"[,;\n>]+", t) if x.strip()]
def parse_number(v):
    if v is None or isinstance(v, bool): return None
    if isinstance(v, (int, float)): return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, dict):
        for k in ("value", "answer", "prediction", "pred", "number", "probability", "p"):
            if k in v:
                g = parse_number(v[k])
                if g is not None: return g
        return None
    t = strip_fence(v); o = json_object(t)
    if o is not None: return parse_number(o)
    m = re.search(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", t.replace(",", ""))
    if not m: return None
    try: x = float(m.group(0))
    except Exception: return None
    return x if math.isfinite(x) else None

# ---------------------------------------------------------------- one item -> (score in [0, 1], valid, second score or None)
def score_item(x, r):
    if x["mode"] == "letter": return float(r["pred"] == x["gold"]), True, None
    t = r.get("text", ""); sc = x["scorer"]; g = x["gold"]
    if sc == "fdb_option_set":
        al = {str(o).strip().upper()[:1] for o in g["spec"]["options"]}; p = parse_letters(t, al); gs = parse_letters(g["answer"], al) or []
        return (0.0, False, None) if p is None else (float(p == gs), True, None)
    if sc == "fdb_ranking_concordant":
        gi = parse_ids(g["answer"]) or []; p = parse_ids(t)
        if p is None or len(p) != len(gi) or set(p) != set(gi): return 0.0, False, None
        pos = {n: i for i, n in enumerate(p)}; n = len(gi)
        return sum(pos[gi[i]] < pos[gi[j]] for i in range(n) for j in range(i + 1, n)) / (n * (n - 1) / 2.0), True, None
    if sc == "fdb_top_k_overlap":
        gi = parse_ids(g["answer"]) or []; p = parse_ids(t); k = int(g["spec"].get("k") or len(gi) or 1)
        if p is None or len(p) != k or len(set(p)) != k: return 0.0, False, None
        return len(set(p) & set(gi)) / float(k), True, None
    if sc == "fdb_numeric_gaussian":
        tr = parse_number(g["answer"]); p = parse_number(t); tol = float(g["spec"].get("tolerance") or 1.0)
        return (0.0, False, None) if p is None or tr is None else (math.exp(-abs(p - tr) / tol), True, None)
    if sc == "fdb_binary":
        o = json_object(t); m = re.match(r"^\s*([01](?:\.\d+)?|\.\d+)\s*$", strip_fence(t)); p = parse_number(o) if o is not None else (float(m.group(1)) if m else None)   # a bare number or a JSON object, nothing else
        if p is None or not 0 <= p <= 1: return 0.0, False, None
        return float((p >= 0.5) == bool(g["truth"])), True, 1 - (p - g["truth"]) ** 2          # second = 1 - Brier
    if sc == "letter_set":
        al = set("ABCDEFGHIJ"); p = parse_letters(t, al); gs = sorted(g)
        if p is None: return 0.0, False, 0.0
        return float(p == gs), True, len(set(p) & set(gs)) / len(set(p) | set(gs))             # second = Jaccard
    if sc == "sample_size":
        p = parse_number(t)
        if p is None or p <= 0: return 0.0, False, None
        return float(abs(p - g) <= 0.30 * g), True, -abs(math.log(p / g))                      # second = minus absolute log ratio
    raise ValueError(sc)

def auroc(s, y):
    s = np.asarray(s, float); y = np.asarray(y, bool)
    if y.all() or not y.any(): return float("nan")
    o = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s):
        m = s == v
        if m.sum() > 1: r[m] = r[m].mean()
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))
def macro(gold, pred, k):
    f = []; rec = []
    for c in range(k):
        tp = sum(1 for a, b in zip(gold, pred) if a == c and b == c); fp = sum(1 for a, b in zip(gold, pred) if a != c and b == c); fn = sum(1 for a, b in zip(gold, pred) if a == c and b != c)
        if tp + fn == 0: continue
        rec.append(tp / (tp + fn)); f.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f)), float(np.mean(rec))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--base", required=True); ap.add_argument("--models", nargs="*", default=[]); ap.add_argument("--suite", default=H + "suite_drugbench.json")
    ap.add_argument("--tag", default="7b"); ap.add_argument("--boot", type=int, default=2000); a = ap.parse_args()
    S = json.load(open(a.suite)); names = [a.base] + a.models; R = {}
    for n in names:
        o = json.load(open(H + f"out/{n}.json")); miss = [x["id"] for x in S if x["id"] not in o["res"]]
        assert not miss, f"{n}: {len(miss)} items without an answer, e.g. {miss[:3]}"
        R[n] = o["res"]
    assert len({json.load(open(H + f"out/{n}.json"))["sha"] for n in names}) == 1, "the models were run on different suites"
    T = collections.defaultdict(list)
    for i, x in enumerate(S): T[(x["bench"], x["task"])].append(i)
    SC = {n: np.array([score_item(x, R[n][x["id"]])[0] for x in S]) for n in names}; VA = {n: np.array([score_item(x, R[n][x["id"]])[1] for x in S]) for n in names}
    tasks = []; rng = np.random.default_rng(20261217)
    for (b, t), ix in T.items():
        x0 = S[ix[0]]; row = dict(bench=b, task=t, n=len(ix), mode=x0["mode"], scorer=x0["scorer"])
        if x0["mode"] == "letter":
            g = [S[i]["gold"] for i in ix]; row["majority"] = max(collections.Counter(g).values()) / len(g); row["labels"] = len(x0["labels"]); row["chance"] = float(np.mean([1 / len(S[i]["labels"]) for i in ix]))
        for n in names:
            d = dict(score=float(SC[n][ix].mean()), valid=float(VA[n][ix].mean()))
            if x0["mode"] == "letter":
                p = [R[n][S[i]["id"]]["pred"] for i in ix]; k = max(len(S[i]["labels"]) for i in ix); d["macro_f1"], d["bal_acc"] = macro(g, p, k)
                d["top_answer_share"] = max(collections.Counter(p).values()) / len(p)
                if all(len(S[i]["labels"]) == 2 and "pos" in S[i]["meta"] for i in ix):
                    d["auroc"] = auroc([R[n][S[i]["id"]]["s"][S[i]["meta"]["pos"]] - R[n][S[i]["id"]]["s"][1 - S[i]["meta"]["pos"]] for i in ix], [S[i]["gold"] == S[i]["meta"]["pos"] for i in ix])
            else:
                s2 = [score_item(S[i], R[n][S[i]["id"]])[2] for i in ix]
                if s2[0] is not None: d["second"] = float(np.mean(s2))
            row[n] = d
        tasks.append(row)
    def boot(ix_by_task, n):        # difference of task-mean scores, clusters resampled over the whole set of tasks
        items = [i for ix in ix_by_task for i in ix]; cl = {}; ci = np.array([cl.setdefault(str(S[i]["meta"].get("cluster") or S[i]["id"]), len(cl)) for i in items])
        d = (SC[n] - SC[a.base])[items]; tk = np.concatenate([np.full(len(ix), j) for j, ix in enumerate(ix_by_task)]); K = len(ix_by_task)
        est = float(np.mean([d[tk == j].mean() for j in range(K)])); out = np.empty(a.boot)
        for s in range(0, a.boot, 200):
            w = rng.multinomial(len(cl), np.full(len(cl), 1 / len(cl)), size=200)[:, ci].astype(float); v = np.zeros(200); m = np.zeros(200)
            for j in range(K):
                wj = w[:, tk == j]; sw = wj.sum(1); ok = sw > 0; v[ok] += (wj[ok] * d[tk == j]).sum(1) / sw[ok]; m[ok] += 1
            out[s:s + 200] = v / np.maximum(m, 1)
        lo, hi = np.percentile(out, [2.5, 97.5]); p = min(1.0, 2 * min((out <= 0).mean(), (out >= 0).mean()) + 1 / a.boot)
        return dict(diff=est, lo=float(lo), hi=float(hi), p=float(p), clusters=len(cl))
    benches = []; B = collections.defaultdict(list); DROP = []
    for (b, t), ix in T.items():      # a task whose reference answer is the same for every item cannot separate models and is left out of the benchmark mean (rule fixed before any run)
        if len({json.dumps(S[i]["gold"], sort_keys=True) if S[i]["scorer"] != "fdb_binary" else S[i]["gold"]["truth"] for i in ix}) == 1: DROP.append(f"{b} | {t} ({len(ix)} items)"); continue
        B[b].append(ix)
    for b, L in B.items():
        row = dict(bench=b, tasks=len(L), n=sum(len(ix) for ix in L))
        for n in names: row[n] = float(np.mean([SC[n][ix].mean() for ix in L]))
        for n in a.models: row["d_" + n] = boot(L, n)
        benches.append(row)
    for n in a.models:              # Holm over benchmarks
        o = sorted(range(len(benches)), key=lambda i: benches[i]["d_" + n]["p"]); run = 0
        for r, i in enumerate(o): run = max(run, min(1.0, benches[i]["d_" + n]["p"] * (len(o) - r))); benches[i]["d_" + n]["p_holm"] = run
    # ---- secondary, not tested: AUROC on the two-answer tasks with a named positive answer. It does not depend on how often a model says yes.
    from scipy.stats import rankdata
    def au_w(sc, y, idx):
        s_, y_ = sc[idx], y[idx]
        if y_.all() or not y_.any(): return np.nan
        r = rankdata(s_); return (r[y_].sum() - y_.sum() * (y_.sum() + 1) / 2) / (y_.sum() * (~y_).sum())
    aurows = []
    for b, L in B.items():
        L2 = [ix for ix in L if all(len(S[i]["labels"] or []) == 2 and "pos" in S[i]["meta"] for i in ix)]
        if not L2: continue
        Y = [np.array([S[i]["gold"] == S[i]["meta"]["pos"] for i in ix]) for ix in L2]
        M = {n: [np.array([R[n][S[i]["id"]]["s"][S[i]["meta"]["pos"]] - R[n][S[i]["id"]]["s"][1 - S[i]["meta"]["pos"]] for i in ix]) for ix in L2] for n in names}
        row = dict(bench=b, tasks=len(L2), n=sum(len(ix) for ix in L2))
        for n in names: row[n] = float(np.nanmean([au_w(M[n][j], Y[j], np.arange(len(L2[j]))) for j in range(len(L2))]))
        CL = []
        for ix in L2:
            cl = collections.defaultdict(list)
            for k, i in enumerate(ix): cl[str(S[i]["meta"].get("cluster") or S[i]["id"])].append(k)
            CL.append([np.array(v) for v in cl.values()])
        bs = {n: [] for n in a.models}
        for _ in range(min(a.boot, 1000)):
            IDX = [np.concatenate([c[k] for k in rng.integers(0, len(c), len(c))]) for c in CL]
            v0 = [au_w(M[a.base][j], Y[j], IDX[j]) for j in range(len(L2))]
            for n in a.models: bs[n].append(np.nanmean([au_w(M[n][j], Y[j], IDX[j]) - v0[j] for j in range(len(L2))]))
        for n in a.models: row["d_" + n] = dict(diff=row[n] - row[a.base], lo=float(np.nanpercentile(bs[n], 2.5)), hi=float(np.nanpercentile(bs[n], 97.5)))
        aurows.append(row)
    allrow = dict(bench="ALL (mean over benchmarks)", tasks=sum(r["tasks"] for r in benches), n=sum(r["n"] for r in benches))
    for n in names: allrow[n] = float(np.mean([r[n] for r in benches]))
    json.dump(dict(base=a.base, models=a.models, suite=os.path.basename(a.suite), benches=benches, all=allrow, tasks=tasks, left_out_one_answer_only=DROP, auroc_two_answer_tasks=aurows), open(H + f"out/score_{a.tag}.json", "w"), indent=1)
    W = []; W.append(f"# {a.tag}: benchmark scores (mean over tasks, 0 to 100), trained minus untrained with 95% interval\n")
    W.append("| benchmark | tasks | items | " + " | ".join(names) + " | " + " | ".join(f"{n} - {a.base}" for n in a.models) + " |"); W.append("|" + "---|" * (3 + len(names) + len(a.models)))
    for r in benches + [allrow]:
        W.append(f"| {r['bench']} | {r['tasks']} | {r['n']} | " + " | ".join(f"{100 * r[n]:.1f}" for n in names) + " | " +
                 " | ".join((f"{100 * r['d_' + n]['diff']:+.1f} [{100 * r['d_' + n]['lo']:+.1f}, {100 * r['d_' + n]['hi']:+.1f}] p {r['d_' + n]['p_holm']:.3f}" if "d_" + n in r else "") for n in a.models) + " |")
    if DROP: W.append("\nLeft out of the means (one reference answer only): " + ", ".join(DROP))
    W.append("\n## two-answer tasks only: AUROC x 100 (does not depend on how often a model says yes; 50 = no information)\n")
    W.append("| benchmark | tasks | items | " + " | ".join(names) + " | " + " | ".join(f"{n} - {a.base}" for n in a.models) + " |"); W.append("|" + "---|" * (3 + len(names) + len(a.models)))
    for r in aurows: W.append(f"| {r['bench']} | {r['tasks']} | {r['n']} | " + " | ".join(f"{100 * r[n]:.1f}" for n in names) + " | " + " | ".join(f"{100 * r['d_' + n]['diff']:+.1f} [{100 * r['d_' + n]['lo']:+.1f}, {100 * r['d_' + n]['hi']:+.1f}]" for n in a.models) + " |")
    NAU = len(aurows)
    W.append("\n## tasks\n"); W.append("| benchmark | task | n | most frequent answer | " + " | ".join(names) + " | valid (generation) |"); W.append("|" + "---|" * (5 + len(names)))
    for r in sorted(tasks, key=lambda r: (r["bench"], r["task"])):
        W.append(f"| {r['bench']} | {r['task']} | {r['n']} | " + (f"{100 * r['majority']:.1f}" if "majority" in r else "") + " | " +
                 " | ".join(f"{100 * r[n]['score']:.1f}" + (f" (AUROC {r[n]['auroc']:.2f})" if "auroc" in r[n] else "") for n in names) + " | " + (" / ".join(f"{100 * r[n]['valid']:.0f}" for n in names) if r["mode"] == "gen" else "") + " |")
    open(H + f"out/score_{a.tag}.md", "w").write("\n".join(W) + "\n"); print("\n".join(W[:len(benches) + 5])); i0 = [i for i, l in enumerate(W) if l.startswith("\n## two-answer")][0]; print("\n".join(W[i0:i0 + 3 + NAU]))
