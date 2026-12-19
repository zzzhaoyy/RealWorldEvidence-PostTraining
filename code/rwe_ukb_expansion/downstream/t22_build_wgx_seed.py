#!/usr/bin/env python3
"""Second (and later) draws of the matched label control WGX on the main bank - 2026-12-07.
WGX (t21_build_label_controls2.py) = the 6,716 training questions that sit in groups of two or more questions sharing cohort, family, form and the two option
names; inside each group the answers (as option NAMES) are permuted, exactly as t20 builds WGS, so nothing links an answer to the entity (or target) that varies
inside a group. Its matched reference GX is the same questions with their true answers. The 2026-12-06 pair was one run each; this script draws the permutation
again with another seed so the pair can be replicated with a new permutation, not only a new training seed.
Check: with --seed 0 the output must equal train/sft_WGX.json row for row (asserted), so the construction is the same as the published one.
Usage: python t22_build_wgx_seed.py --seed 1  ->  train/sft_WGX_s1.json (+ counts printed)."""
import json, random, collections, copy, ast, argparse
ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, required=True); a = ap.parse_args()
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; H = B + "downstream/"
S = json.load(open(B + "data/sft_joint.json"))
def msgs(r): m = r["messages"]; return ast.literal_eval(m) if isinstance(m, str) else m
def letter(r): return msgs(r)[-1]["content"]
def opts(u):
    rest = u.split("\n\nOptions:\n", 1)[1]; L = rest.split("\n\n")[0].split("\n"); assert L[0][:3] == "A. " and L[1][:3] == "B. " and L[2] == "C. no clear difference", L; return L[0][3:], L[1][3:]
def with_letter(r, x):
    r = copy.deepcopy(r); m = msgs(r); assert m[-1]["role"] == "assistant" and m[-1]["content"] in "ABC"; m[-1]["content"] = x; r["messages"] = m; r["gold"] = str("ABC".index(x)); return r
G = collections.defaultdict(list)
for i, r in enumerate(S):
    x, y = opts(msgs(r)[1]["content"]); G[(r["cohort"], r["family"], r["form"], frozenset((x, y)))].append(i)
# identical to t20: one rng over all groups in the same sorted order (groups of one are drawn too, so the stream matches t20 for seed 0)
rng = random.Random(a.seed); wgs = [None] * len(S)
for k, ix in sorted(G.items(), key=lambda kv: str(sorted(kv[0][3])) + kv[0][0] + kv[0][1] + kv[0][2]):
    names = []
    for i in ix:
        x, y = opts(msgs(S[i])[1]["content"]); names.append({"A": x, "B": y, "C": None}[letter(S[i])])
    perm = names[:]; rng.shuffle(perm)
    for i, nm in zip(ix, perm):
        x, y = opts(msgs(S[i])[1]["content"]); wgs[i] = with_letter(S[i], "C" if nm is None else "A" if nm == x else "B")
keep = sorted(i for ix in G.values() if len(ix) >= 2 for i in ix); wgx = [wgs[i] for i in keep]
for ix in G.values():                                   # every group keeps its answer names exactly
    if len(ix) >= 2:
        nm = lambda r: {"A": opts(msgs(r)[1]["content"])[0], "B": opts(msgs(r)[1]["content"])[1], "C": None}[letter(r)]
        assert collections.Counter(nm(S[i]) for i in ix) == collections.Counter(nm(wgs[i]) for i in ix)
if a.seed == 0:
    ref = json.load(open(H + "train/sft_WGX.json")); assert len(ref) == len(wgx) and all(r["id"] == w["id"] and letter(r) == letter(w) for r, w in zip(ref, wgx)), "seed 0 does not reproduce sft_WGX.json"
    print("seed 0 reproduces train/sft_WGX.json:", len(wgx), "questions"); raise SystemExit
agree = round(100 * sum(letter(w) == letter(S[i]) for w, i in zip(wgx, keep)) / len(keep), 1)
json.dump(wgx, open(H + f"train/sft_WGX_s{a.seed}.json", "x"))
print(dict(seed=a.seed, questions=len(wgx), target_equals_true=agree, letters=dict(collections.Counter(letter(r) for r in wgx))))
