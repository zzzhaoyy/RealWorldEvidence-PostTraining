#!/usr/bin/env python3
"""More label controls on the REAL training questions of the main model (data/sft_joint.json, 9,592 questions; questions, options and order unchanged) - 2026-12-06.
They complete t20_build_label_controls.py (INV, WGS) with the controls run on the causal bank (CVD_ModelBased/discovery/causal_long/l31_sft.py --labels):
  SHF  the answer letters permuted among the questions of one cohort x family x form. The two named options are printed in random order, so a permuted letter is
       unrelated to the content; each family keeps its share of 'no clear difference'. Tests: is the gain produced by answer shares / the format alone?
  RND  a letter A / B / C drawn uniformly. Tests: does training on such questions help whatever the targets are?
  WGX  the WGS control without the questions it cannot touch: only groups of two or more questions that share cohort, family, form and the two option names
       (one-entity form: same two targets, the entity differs; two-entity form: same two entities, the target differs); answers permuted inside each group exactly
       as in WGS. Nothing in this training set links an answer to the entity (or target) that varies inside a group.
  GX   the same questions as WGX with their true answers: the matched reference for WGX.
Seed 0. Outputs train/sft_SHF.json, sft_RND.json, sft_WGX.json, sft_GX.json (row format of sft_joint.json) and train/label_controls2.json (counts).
Controls with deliberately wrong answers on real questions, used only to train negative-control models; no gold is changed anywhere."""
import json, random, collections, copy, ast
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; H = B + "downstream/"
S = json.load(open(B + "data/sft_joint.json")); W = json.load(open(H + "train/sft_WGS.json")); assert [r["id"] for r in S] == [r["id"] for r in W]
def msgs(r): m = r["messages"]; return ast.literal_eval(m) if isinstance(m, str) else m
def letter(r): return msgs(r)[-1]["content"]
def opts(u):
    rest = u.split("\n\nOptions:\n", 1)[1]; L = rest.split("\n\n")[0].split("\n"); assert L[0][:3] == "A. " and L[1][:3] == "B. " and L[2] == "C. no clear difference", L; return L[0][3:], L[1][3:]
def with_letter(r, x):
    r = copy.deepcopy(r); m = msgs(r); assert m[-1]["role"] == "assistant" and m[-1]["content"] in "ABC"; m[-1]["content"] = x; r["messages"] = m; r["gold"] = str("ABC".index(x)); return r
rng = random.Random(0); F = collections.defaultdict(list)
for i, r in enumerate(S): F[(r["cohort"], r["family"], r["form"])].append(i)
shf = [None] * len(S)
for k in sorted(F):
    L = [letter(S[i]) for i in F[k]]; rng.shuffle(L)
    for i, x in zip(F[k], L): shf[i] = with_letter(S[i], x)
for k, ix in F.items(): assert collections.Counter(letter(S[i]) for i in ix) == collections.Counter(letter(shf[i]) for i in ix)
rnd = [with_letter(r, rng.choice("ABC")) for r in S]
G = collections.defaultdict(list)
for i, r in enumerate(S): G[(r["cohort"], r["family"], r["form"], frozenset(opts(msgs(r)[1]["content"])))].append(i)
keep = sorted(i for ix in G.values() if len(ix) >= 2 for i in ix); wgx = [W[i] for i in keep]; gx = [copy.deepcopy(S[i]) for i in keep]
mixed = sum(len(ix) for ix in G.values() if len(ix) >= 2 and len({(opts(msgs(S[i])[1]["content"])[0] if letter(S[i]) == "A" else opts(msgs(S[i])[1]["content"])[1] if letter(S[i]) == "B" else None) for i in ix}) > 1)
agree = lambda X, ids: round(100 * sum(letter(X[j]) == letter(S[i]) for j, i in enumerate(ids)) / len(ids), 1)
info = dict(questions=len(S), shf_target_equals_true=agree(shf, range(len(S))), rnd_target_equals_true=agree(rnd, range(len(S))), wgs_target_equals_true=agree(W, range(len(S))),
            wgx_questions=len(keep), wgx_groups=sum(len(ix) >= 2 for ix in G.values()), wgx_target_equals_true=agree(wgx, keep), wgx_questions_in_groups_with_more_than_one_answer=mixed,
            letters=dict(true=dict(collections.Counter(letter(r) for r in S)), shf=dict(collections.Counter(letter(r) for r in shf)), rnd=dict(collections.Counter(letter(r) for r in rnd)), wgx=dict(collections.Counter(letter(r) for r in wgx)), gx=dict(collections.Counter(letter(r) for r in gx))),
            wgx_by_cohort_form=dict(collections.Counter(S[i]["cohort"] + "|" + S[i]["form"] for i in keep)))
for nm, X in (("SHF", shf), ("RND", rnd), ("WGX", wgx), ("GX", gx)): json.dump(X, open(H + f"train/sft_{nm}.json", "x"))
json.dump(info, open(H + "train/label_controls2.json", "w"), indent=1); print(json.dumps(info, indent=1))
