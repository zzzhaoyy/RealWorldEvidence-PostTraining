#!/usr/bin/env python3
"""Why does CPT help so little? Part 5: the ladder from 'CPT' to 'SFT' (2026-12-03). Every arm is tested the same way (frozen_scripts/evaluate_stage.py: chat template,
letters A/B/C, both option orders); only what the model was TRAINED on differs. Arms from top to bottom move one property at a time:
  untrained
  CPT single effects   text that states one effect at a time (the cohort evidence written out); loss on every token                       8 runs
  X3                   the 9,592 training comparisons and their verified answers as sentences (no options, no letter); loss on every token   1 run
  F0                   the same 9,592 questions with their options listed and the answer written out in words (no letter), plain text, all tokens  1 run
  F1                   the same 9,592 questions WITH their options and the answer letter, plain text, loss on every token                    1 run
  F2                   as F1, loss on the answer letter only                                                                                 1 run
  F3                   chat template as SFT, loss on every token                                                                             1 run
  SFT                  chat template, loss on the answer letter only                                                                         2 seeds
Columns: three-option accuracy on entities never trained on (UKB / MIMIC, one-entity 'w' and two-entity 'x'); on UKB the forced choice between the two directions on the
questions with a direction ('dir'), the accuracy on 'no clear difference' questions ('none') and how often the model says 'no clear difference' ('says').
Pair-balanced accuracy (downstream/d25_within_pair.py; ANY answer that ignores the entity [one-entity form] or the target [two-entity form] scores exactly 50) on the forced choice.
Differences to SFT: paired over questions; related-entity CLUSTERS resampled (2,000 draws, seed 0), a question weighted by the product of the multiplicities of its
distinct clusters. 2026-12-12 (audit S3): (1) before this date the entities themselves were resampled (pid, pid_b), so linked entities such as diabetic eye disease
and type 2 diabetes counted as independent; the clusters now come from the question registry (UKB metadata cluster / cluster_b; MIMIC condition_clusters, every condition of the question, as in the main analysis).
(2) the difference used only the FIRST run of each arm while the table showed the mean over runs; both now use every run of the arm (run answers averaged, clusters
resampled, training-seed uncertainty not included, as stated in the paper).
Output: a31_format.txt / .json"""
import json, os, collections, ast
import numpy as np
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; W = B + "cpt_focus_v1/why_cpt/"
ARMS = [("untrained", [B + "runs/base/eval_base"]),
        ("CPT: single-effect statements", [B + f"runs/cpt_small_seed{s}/eval_cpt" for s in (0, 1)] + [B + f"composite_fix_v3/training/runs/cpt_{k}_seed{s}/eval_cpt" for k in ("medium", "full", "broad") for s in (0, 1)]),
        ("X3: comparisons as sentences, all tokens", [W + "runs/X3_cpt_compare/eval"]),
        ("F0: options listed, answer in words, all tokens", [W + "runs/F0_text_qa_words/eval"]),
        ("F1: question+options+letter, text, all tokens", [W + "runs/F1_text_qa_all/eval"]),
        ("F2: same text, loss on the letter", [W + "runs/F2_text_qa_answer/eval"]),
        ("F3: chat template, all tokens", [W + "runs/F3_chat_all/eval"]),
        ("SFT: chat template, loss on the letter", [B + f"runs/no_cpt_sft_seed{s}/eval_sft" for s in (0, 1)])]
Q = {q["id"]: q for q in json.load(open(B + "data/eval_questions.json"))}
FILES = ["ukb__test__within", "ukb__test__cross", "mimic__test__within", "mimic__test__cross"]
def meta(q): m = q["metadata"]; return ast.literal_eval(m) if isinstance(m, str) else m
def load(d, f):
    x = json.load(open(f"{d}/{f}.json")); g = np.array(x["gold"]); s = np.array(x["s_orig"]) + np.array(x["s_swap"])[:, [1, 0, 2]]
    return dict(ids=x["ids"], g=g, p=np.array(x["pred_free"]), fc=s[:, :2].argmax(1))
def pairkey(i):                      # the group in which an entity-blind (one-entity form) or target-blind (two-entity form) answer cannot beat 50
    q = Q[i]; m = meta(q); return (q["family"],) + tuple(sorted((str(m["pid"]), str(m["pid_b"])) if "pid_b" in m else (str(m["a"]), str(m["b"]))))
def winner(i, g): m = meta(Q[i]); return str([m["pid"], m["pid_b"]][g] if "pid_b" in m else [m["a"], m["b"]][g])
def clusters(i):
    """the distinct related-entity clusters a question depends on, never the entity ids themselves. UKB: the clusters of the withheld entities (metadata cluster,
    cluster_b). MIMIC: condition_clusters of the registry, the clusters of every condition in the question, exactly as downstream/d00_build_suite.py passes them to
    the main analysis (d25_within_pair.py)."""
    q = Q[i]; m = meta(q)
    cs = [str(m["cluster"])] + ([str(m["cluster_b"])] if "pid_b" in m else []) if "cluster" in m else [str(c) for c in q["condition_clusters"]]
    assert cs and ("cluster" in m) == (q["cohort"] == "ukb"), i
    return list(dict.fromkeys(cs))
def balanced(ok, ids, g, w=None):
    G = collections.defaultdict(lambda: collections.defaultdict(list)); w = np.ones(len(ids)) if w is None else w
    for k, i in enumerate(ids):
        if g[k] != 2 and w[k] > 0: G[pairkey(i)][winner(i, g[k])].append(k)
    num = den = 0.0
    for v in G.values():
        if len(v) != 2: continue
        a, b = v.values(); wa, wb = w[a].sum(), w[b].sum(); m = min(wa, wb); num += m * ((ok[a] * w[a]).sum() / wa + (ok[b] * w[b]).sum() / wb) / 2; den += m
    return 100 * num / den if den else float("nan"), sum(len(v) == 2 for v in G.values())
def stats(x):
    g, p, fc = x["g"], x["p"], x["fc"]; d = g != 2; r = dict(acc=100 * (p == g).mean(), dir=100 * (fc == g)[d].mean(), none=100 * (p == g)[~d].mean() if (~d).any() else float("nan"), says=100 * (p == 2).mean())
    r["bal"], r["pairs"] = balanced(fc == g, x["ids"], g); return r
res = {}; raw = {}
for name, dirs in ARMS:
    dirs = [d for d in dirs if os.path.exists(d + "/summary.json")]
    if not dirs: continue
    raw[name] = [{f: load(d, f) for f in FILES} for d in dirs]
    res[name] = {f: {k: float(np.mean([stats(r[f])[k] for r in raw[name]])) for k in ("acc", "dir", "none", "says", "bal", "pairs")} for f in FILES}; res[name]["runs"] = len(dirs)
_prep = {}
def prep(f, n=2000):
    """per file, once: the mixed groups as index arrays and the 2,000 resampling weight vectors (entities resampled; a question counts with the product of the
    multiplicities of its entities)"""
    if f not in _prep:
        x = raw["untrained"][0][f]; ids, g = x["ids"], x["g"]; G = collections.defaultdict(lambda: collections.defaultdict(list))
        for k, i in enumerate(ids):
            if g[k] != 2: G[pairkey(i)][winner(i, g[k])].append(k)
        G = [[np.array(s) for s in v.values()] for v in G.values() if len(v) == 2]
        cl = [clusters(i) for i in ids]; names = sorted({c for cs in cl for c in cs}); ix = {c: k for k, c in enumerate(names)}; K = max(len(c) for c in cl); M = np.full((len(ids), K), len(names))
        for r, cs in enumerate(cl): M[r, :len(cs)] = [ix[c] for c in cs]
        rng = np.random.default_rng(0); Wt = [np.append(np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names)), 1).astype(float)[M].prod(1) for _ in range(n)]
        _prep[f] = (G, Wt)
    return _prep[f]
def balw(ok, G, w):
    num = den = 0.0
    for a, b in G:
        wa, wb = w[a].sum(), w[b].sum()
        if wa == 0 or wb == 0: continue
        m = min(wa, wb); num += m * ((ok[a] * w[a]).sum() / wa + (ok[b] * w[b]).sum() / wb) / 2; den += m
    return 100 * num / den if den else float("nan")
def diff(a, b, f, what):
    """a - b on file f for what in acc / dir / bal, entities resampled"""
    ra, rb = [r[f] for r in raw[a]], [r[f] for r in raw[b]]; g = ra[0]["g"]; assert all(x["ids"] == ra[0]["ids"] for x in ra + rb); G, Wt = prep(f); d = g != 2
    def val(w):
        out = []
        for runs in (ra, rb):          # every run of the arm, as in the table
            if what == "acc": out.append(np.mean([100 * ((x["p"] == g) * w).sum() / w.sum() for x in runs]))
            elif what == "dir": out.append(np.mean([100 * ((x["fc"] == g) * w)[d].sum() / w[d].sum() for x in runs]))
            else: out.append(np.mean([balw((x["fc"] == g).astype(float), G, w) for x in runs]))
        return out[0] - out[1]
    pt = val(np.ones(len(g))); bs = [val(w) for w in Wt if w.sum() > 0 and (what != "dir" or w[d].sum() > 0)]
    return [float(pt), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))]
lines = []
def L(s=""): print(s, flush=True); lines.append(s)
SHORT = dict(ukb__test__within="UKB w", ukb__test__cross="UKB x", mimic__test__within="MIM w", mimic__test__cross="MIM x")
L("Three-option accuracy on entities never trained on (%). n: " + ", ".join(f"{SHORT[f]} {len(raw['untrained'][0][f]['ids']):,}" for f in FILES))
L(f"{'trained on':46s} {'runs':>4s} | " + " ".join(f"{SHORT[f]:>6s}" for f in FILES) + " | UKB w: dir  none  says | UKB x: dir  none  says")
for n, r in res.items(): L(f"{n:46s} {r['runs']:4d} | " + " ".join(f"{r[f]['acc']:6.1f}" for f in FILES) + " | " + " | ".join(f"     {r[f]['dir']:5.1f} {r[f]['none']:5.1f} {r[f]['says']:5.1f}" for f in FILES[:2]))
L("\nPair-balanced accuracy, forced choice (any entity-blind / target-blind answer = 50). Mixed pairs: " + ", ".join(f"{SHORT[f]} {int(res['untrained'][f]['pairs'])}" for f in FILES))
for n, r in res.items(): L(f"{n:46s} {r['runs']:4d} | " + " ".join(f"{r[f]['bal']:6.1f}" for f in FILES))
J = dict(res=res, diff={}, interval_rule="clusters resampled; every run of both arms averaged", clusters={f: len({c for i in raw["untrained"][0][f]["ids"] for c in clusters(i)}) for f in FILES},
         entities={f: len({str(p) for i in raw["untrained"][0][f]["ids"] for p in (meta(Q[i])["pid"], meta(Q[i]).get("pid_b")) if p is not None}) for f in FILES})
S = "SFT: chat template, loss on the letter"
L("\nDifference to SFT, every run of both arms (paired over questions; related-entity clusters resampled; point [2.5%, 97.5%])")
for what, lab in (("acc", "three-option accuracy"), ("dir", "forced choice on directional questions"), ("bal", "pair-balanced accuracy")):
    L(f"  {lab}")
    for n in res:
        if n == S: continue
        out = []
        for f in FILES:
            d = diff(n, S, f, what); J["diff"][f"{n}|{f}|{what}"] = d; out.append(f"{SHORT[f]} {d[0]:+5.1f} [{d[1]:+5.1f}, {d[2]:+5.1f}]")
        L(f"    {n:46s} " + "   ".join(out))
open(W + "a31_format.txt", "w").write("\n".join(lines) + "\n"); json.dump(J, open(W + "a31_format.json", "w"), indent=1)
