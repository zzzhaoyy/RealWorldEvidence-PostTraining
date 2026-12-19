#!/usr/bin/env python3
"""Two label controls on the REAL training questions of the main model (data/sft_joint.json, 9,592 questions; questions, options and order unchanged) - 2026-12-03.
They ask HOW training on some entities moves the answers on entities never trained on.
  INV  every directional answer is inverted (A <-> B); 'no clear difference' stays. If training teaches a general read-out of what the model already 'believes'
       about which effect is larger, the inversion should carry over to unseen entities (rank score below 50 there). If training only stores the trained facts
       and target habits, unseen entities should stay near the untrained ranking.
  WGS  answers shuffled WITHIN groups of questions that share family, form and the two option names (one-entity form: same two targets, the entity differs;
       two-entity form: same two entities, the target differs). Every group keeps exactly its answer counts, so everything an entity-blind (or target-blind)
       rule can learn is preserved; what is destroyed is which ENTITY (or target) goes with which answer. If the gain on unseen entities needs correct
       entity-specific answers, it should disappear here; if it comes from format and target habits, it should stay.
Seed 0. Outputs train/sft_INV.json, train/sft_WGS.json (same row format as sft_joint.json) and train/label_controls.json (counts).
These are controls with deliberately wrong answers on real questions, used only for training negative-control models; no gold is changed anywhere."""
import json, random, collections, copy, ast
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; H = B + "downstream/"
S = json.load(open(B + "data/sft_joint.json"))
def msgs(r): m = r["messages"]; return ast.literal_eval(m) if isinstance(m, str) else m
def opts(u):
    rest = u.split("\n\nOptions:\n", 1)[1]; L = rest.split("\n\n")[0].split("\n"); assert L[0][:3] == "A. " and L[1][:3] == "B. " and L[2] == "C. no clear difference", L; return L[0][3:], L[1][3:]
def with_letter(r, x):
    r = copy.deepcopy(r); m = msgs(r); assert m[-1]["role"] == "assistant" and m[-1]["content"] in "ABC"; m[-1]["content"] = x; r["messages"] = m; r["gold"] = str("ABC".index(x)); return r
inv = []; n_inv = 0
for r in S:
    x = msgs(r)[-1]["content"]; y = {"A": "B", "B": "A", "C": "C"}[x]; n_inv += x != y; inv.append(with_letter(r, y))
G = collections.defaultdict(list)
for i, r in enumerate(S):
    a, b = opts(msgs(r)[1]["content"]); G[(r["cohort"], r["family"], r["form"], frozenset((a, b)))].append(i)
rng = random.Random(0); wgs = [None] * len(S); changed = 0; sizes = collections.Counter()
for k, ix in sorted(G.items(), key=lambda kv: str(sorted(kv[0][3])) + kv[0][0] + kv[0][1] + kv[0][2]):
    names = []
    for i in ix:
        a, b = opts(msgs(S[i])[1]["content"]); x = msgs(S[i])[-1]["content"]; names.append({"A": a, "B": b, "C": None}[x])
    perm = names[:]; rng.shuffle(perm); sizes[min(len(ix), 10)] += 1
    for i, nm in zip(ix, perm):
        a, b = opts(msgs(S[i])[1]["content"]); y = "C" if nm is None else "A" if nm == a else "B"; changed += y != msgs(S[i])[-1]["content"]; wgs[i] = with_letter(S[i], y)
for i, r in enumerate(S): assert wgs[i]["id"] == r["id"] and inv[i]["id"] == r["id"]
# check: answer counts per group identical
for k, ix in G.items():
    c0 = collections.Counter(); c1 = collections.Counter()
    for i in ix:
        a, b = opts(msgs(S[i])[1]["content"]); c0[{"A": a, "B": b, "C": None}[msgs(S[i])[-1]["content"]]] += 1; c1[{"A": a, "B": b, "C": None}[msgs(wgs[i])[-1]["content"]]] += 1
    assert c0 == c1
json.dump(inv, open(H + "train/sft_INV.json", "w")); json.dump(wgs, open(H + "train/sft_WGS.json", "w"))
info = dict(questions=len(S), inverted=n_inv, groups=len(G), group_sizes={str(k): v for k, v in sorted(sizes.items())}, wgs_changed=changed,
            wgs_in_groups_of_one=sum(len(ix) for ix in G.values() if len(ix) == 1))
json.dump(info, open(H + "train/label_controls.json", "w"), indent=1); print(info)
