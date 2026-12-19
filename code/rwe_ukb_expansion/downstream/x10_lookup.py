#!/usr/bin/env python3
"""Exploration experiment, step 1 (headroom): is there anything for a look-up policy to learn?
Setting: a NEW entity (never trained on). Before answering comparison questions about it, the model may look up k facts about that entity in the cohort
(region-D estimates of the entity's effect on OTHER targets than the two being compared). A policy trained by RL would choose WHICH facts to look up.
Before building that policy we measure the room it has: closed book  vs  one random fact  vs  the single best fact per entity (chosen on half of the
entity's questions, scored on the other half)  vs  two random facts. If 'best' is not clearly above 'random', choosing facts cannot help and RL has nothing to explore.
  build   training file for an evidence-aware answerer: UK Biobank within questions of the training entities, each once closed-book and once with 1-3 random facts
  eval    the conditions above on the within questions of the TEST entities (answers position-free)
Facts are region-D estimates from the effect grid (no patient data). Usage: python x10_lookup.py build | CUDA_VISIBLE_DEVICES=<gpu> python x10_lookup.py eval --adapter DIR"""
import json, os, sys, math, random, argparse, collections
import numpy as np
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; DS = B + "downstream/"; M7 = "/path/to/scratch/models/Qwen2.5-7B-Instruct"
sys.path.insert(0, D); sys.path.insert(0, D + "kgx"); import dv_spec as S, kgenv as K
G = json.load(open(D + "out/rl/grid.json")); CELL = collections.defaultdict(list)
for pid, cs in G.items():
    for c in cs:
        if c.get("d") is not None and c.get("se") and math.isfinite(c["d"]): CELL[(pid, c["fam"])].append(c)
def fact(c):
    f, t, d = c["fam"], c["target"], c["d"]; ratio = S.scale_of(c["claim"]) == "logratio"
    if f == "C2D": return f"new diagnosis of {t} after baseline: rate ratio {math.exp(d):.2f}"
    if f == "B2C": return f"baseline {t}: hazard ratio {math.exp(d):.2f} per SD"
    if f == "C2B": return f"{t}: standardised mean difference {d:+.2f} SD"
    if f == "G2B": return f"baseline {t}: per-allele effect {d:+.3f} SD"
    if f == "G2D": return f"{t}: per-allele odds ratio {math.exp(d):.2f}"
    if f == "G2C": return f"variant {K.GENE.get(t, '')} {t}: per-allele odds ratio {math.exp(d):.2f}".replace("  ", " ")
    return f"{t}: change after the first prescription {d:+.2f} SD"
def prompt(q, facts):
    m = K.prompt(q, "none")
    if not facts: return m
    u = m[1]["content"]; head, tail = u.split("\n\nOptions:", 1)
    return [m[0], {"role": "user", "content": head + "\n\nLooked up in the cohort for the same entity (discovery region):\n" + "\n".join("- " + fact(c) for c in facts) + "\n\nOptions:" + tail}]
def cands(q): return [c for c in CELL[(q["pid"], q["fam"])] if c["target"] not in (q["a"], q["b"])]
ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--adapter", default=""); ap.add_argument("--M", type=int, default=12); ap.add_argument("--bs", type=int, default=32); a = ap.parse_args()
if a.mode == "build":
    rnd = random.Random(0); rows = []
    for q in K.questions("within", "train"):
        rows.append(dict(id="k0|" + q["qid"], source_split="train", messages=prompt(q, []) + [{"role": "assistant", "content": "ABC"[q["gold"]]}])); c = cands(q)
        if c: k = min(len(c), rnd.choice([1, 2, 3])); rows.append(dict(id=f"k{k}|" + q["qid"], source_split="train", messages=prompt(q, rnd.sample(c, k)) + [{"role": "assistant", "content": "ABC"[q["gold"]]}]))
    os.makedirs(DS + "train", exist_ok=True); json.dump(rows, open(DS + "train/lookup_answerer.json", "w")); print("answerer training rows", len(rows), "| with facts", sum(not r["id"].startswith("k0") for r in rows)); print(rows[-1]["messages"][1]["content"][:900])
else:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(M7); tok.padding_side = "left"; m = AutoModelForCausalLM.from_pretrained(M7, dtype=torch.bfloat16, device_map={"": 0}); m = PeftModel.from_pretrained(m, a.adapter); m.eval()
    LET = [[tok.encode(x, add_special_tokens=False)[0] for x in (c, " " + c)] for c in "ABC"]
    def answers(items):
        """items: list of (question, facts); position-free answer for each"""
        def sc(swapped):
            ps = [tok.apply_chat_template(prompt(dict(q, options=[q["options"][1], q["options"][0], q["options"][2]]) if swapped else q, f), tokenize=False, add_generation_prompt=True) for q, f in items]
            order = sorted(range(len(ps)), key=lambda i: len(ps[i])); out = np.zeros((len(ps), 3), np.float32)
            for i in range(0, len(order), a.bs):
                ix = order[i:i + a.bs]; enc = tok([ps[j] for j in ix], return_tensors="pt", padding=True).to(0)
                with torch.inference_mode(): lp = torch.log_softmax(m(**enc).logits[:, -1].float(), -1)
                out[ix] = torch.stack([lp[:, ids].max(1).values for ids in LET], 1).cpu().numpy()
            return out
        return (sc(False) + sc(True)[:, [1, 0, 2]]).argmax(1)
    Q = K.questions("within", "test"); grp = collections.defaultdict(list)
    for q in Q: grp[(q["pid"], q["fam"])].append(q)
    rnd = random.Random(1); items = []; index = []          # index: (group, condition, fact target or None, question idx in group)
    for g, qs in grp.items():
        allc = CELL[g]; pick = rnd.sample(allc, min(a.M, len(allc)))
        for i, q in enumerate(qs):
            items.append((q, [])); index.append((g, "k0", None, i)); c = cands(q)
            for r in range(2):
                if len(c) >= 2: items.append((q, rnd.sample(c, 2))); index.append((g, f"rand2_{r}", None, i))
            for cj in pick:
                if cj["target"] not in (q["a"], q["b"]): items.append((q, [cj])); index.append((g, "one", cj["target"], i))
    print("groups (test entity x family)", len(grp), "| questions", len(Q), "| prompts", len(items), flush=True); pred = answers(items)
    R = collections.defaultdict(dict)
    for (g, cond, t, i), p in zip(index, pred): R[g][(cond, t, i)] = int(p == grp[g][i]["gold"])
    json.dump([dict(group=list(g), cond=c, target=t, i=i, ok=v) for g, d in R.items() for (c, t, i), v in d.items()], open(DS + "out/lookup_headroom_raw.json", "w"))
    rows = []
    for g, d in R.items():
        n = len(grp[g]); k0 = np.array([d[("k0", None, i)] for i in range(n)], float); ts = sorted({t for (c, t, i) in d if c == "one"}); half = np.array([i % 2 == 0 for i in range(n)])
        A = np.full((len(ts), n), np.nan)
        for (c, t, i), v in d.items():
            if c == "one": A[ts.index(t), i] = v
        if len(ts) < 3 or n < 8: continue
        r2 = np.nanmean([[d.get((f"rand2_{r}", None, i), np.nan) for i in range(n)] for r in range(2)])
        best = []
        for sel, sco in ((half, ~half), (~half, half)):
            j = int(np.nanargmax(np.nanmean(A[:, sel], 1))); best.append(np.nanmean(A[j, sco]))
        rows.append(dict(group=g, n=n, k0=k0.mean(), one_random=float(np.nanmean(A)), one_best_cv=float(np.mean(best)), one_best_insample=float(np.nanmax(np.nanmean(A, 1))), two_random=float(r2), kind=g[0][0], fam=g[1]))
    w = np.array([r["n"] for r in rows], float); rng = np.random.default_rng(0)
    def stat(key, sub=None):
        ix = [i for i, r in enumerate(rows) if sub is None or sub(r)]; v = np.array([rows[i][key] for i in ix]); ww = w[ix]; bs = []
        for _ in range(2000): b = rng.integers(0, len(ix), len(ix)); bs.append((v[b] * ww[b]).sum() / ww[b].sum())
        return 100 * (v * ww).sum() / ww.sum(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
    def diff(k1, k2):
        v = np.array([r[k1] - r[k2] for r in rows]); bs = []
        for _ in range(2000): b = rng.integers(0, len(rows), len(rows)); bs.append((v[b] * w[b]).sum() / w[b].sum())
        return 100 * (v * w).sum() / w.sum(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)
    out = dict(groups=len(rows), questions=int(w.sum()), **{k: stat(k) for k in ("k0", "one_random", "one_best_cv", "one_best_insample", "two_random")}, best_minus_random=diff("one_best_cv", "one_random"), random_minus_closed=diff("one_random", "k0"), two_minus_closed=diff("two_random", "k0"),
               by_family={f: dict(n=int(sum(r["n"] for r in rows if r["fam"] == f)), **{k: stat(k, lambda r, f=f: r["fam"] == f)[0] for k in ("k0", "one_random", "one_best_cv", "two_random")}) for f in sorted({r["fam"] for r in rows})})
    json.dump(out, open(DS + "out/lookup_headroom.json", "w"), indent=1)
    print(f"test entities x families {len(rows)} ({int(w.sum())} questions; intervals resample entity-family groups)")
    for k, lab in (("k0", "closed book"), ("one_random", "one random fact"), ("one_best_cv", "best single fact per entity (chosen on half, scored on the other half)"), ("one_best_insample", "best single fact, in-sample (optimistic)"), ("two_random", "two random facts")): print(f"  {lab:70s} {out[k][0]:5.1f} [{out[k][1]:.1f}, {out[k][2]:.1f}]")
    for k, lab in (("random_minus_closed", "one random fact minus closed book"), ("two_minus_closed", "two random facts minus closed book"), ("best_minus_random", "best fact (cross-fitted) minus random fact  = room for a look-up policy")): print(f"  {lab:70s} {out[k][0]:+5.1f} [{out[k][1]:+.1f}, {out[k][2]:+.1f}]")
    print("  by family:", json.dumps({f: {k: round(v, 1) for k, v in d.items()} for f, d in out["by_family"].items()}))
