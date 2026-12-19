"""Retrieval in-context baseline (2026-12-08, review: 'give the untrained model the training evidence in context instead of training it').
For every core UK Biobank test comparison, the eight most relevant SOLVED training questions are put in the system prompt after the answer rule (wording of
d47_frontier_told_rule.RULE, as in x84 suite_rule / suite_ruleex). Relevance, among training questions of the same family and form:
  two targets (one entity, targets a, b): number of shared targets (2 = same target pair), then name similarity of the entities;
  two entities (one target t, entities p1, p2): same target t, then name similarity of the entities (the better of the two test entities).
Name similarity = cosine of character-trigram TF-IDF vectors over the training entity names (as in x86 part C). Test entities never occur in training,
so retrieval can bring the same targets and similar entities, not the test entity itself. Writes suite_retr.json (mode 600) for d10_eval.py --suite."""
import json, os, re, ast, collections
import numpy as np
H = "/path/to/workspace/rwe_ukb_expansion_20261130/downstream/"
D = "/path/to/workspace/CVD_ModelBased/discovery/"
src = open(H + "d47_frontier_told_rule.py").read()
RULE = ast.literal_eval([n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "RULE"][0].value)
T2 = json.load(open(H + "out/rl/table2.json")) if os.path.exists(H + "out/rl/table2.json") else json.load(open(D + "out/rl/table2.json"))
NAME = {p: v["entity"] for p, v in T2.items()}
def grams(s): s = " " + re.sub(r"[_\-]+", " ", s.lower()) + " "; return collections.Counter(s[i:i + 3] for i in range(len(s) - 2))
TRAIN_ENT = [p for p, v in T2.items() if v["split"] == "train"]
DF = collections.Counter(g for p in TRAIN_ENT for g in set(grams(NAME[p])))
def vec(p):
    c = grams(NAME.get(p, p.split("_", 1)[-1])); v = {g: n * np.log((1 + len(TRAIN_ENT)) / (1 + DF.get(g, 0))) for g, n in c.items()}
    z = np.sqrt(sum(x * x for x in v.values())) or 1.0; return {g: x / z for g, x in v.items()}
_V = {}
def sim(p, q):
    if p not in _V: _V[p] = vec(p)
    if q not in _V: _V[q] = vec(q)
    a, b = _V[p], _V[q]; return sum(a.get(g, 0) * w for g, w in b.items())
TR = [r for r in json.load(open(H + "train/sft_max.json")) if r["cohort"] == "ukb" and r["source_split"] == "train" and r["form"] in ("within", "cross")]
for r in TR:
    p = r["id"].split("|")
    if r["form"] == "within": r["_ents"], r["_tg"] = (p[2],), frozenset((p[4], p[5]))
    else: r["_ents"], r["_tg"] = (p[5], p[6]), frozenset((p[4],))
POOL = collections.defaultdict(list)
for r in TR: POOL[(r["family"], r["form"])].append(r)
LET = "ABC"
def retrieve(x, k=8):
    m = x["meta"]; form = x["set"].split("_")[-1]
    if form == "within": ents, tg = (m["pid"],), frozenset((m["a"], m["b"]))
    else: ents, tg = (m["pid"], m["pid_b"]), frozenset((m["target"],))
    sc = sorted(((len(r["_tg"] & tg), max(sim(e, f) for e in ents for f in r["_ents"]), r["id"], r) for r in POOL[(m["family"], form)]), key=lambda t: (-t[0], -t[1], t[2]))
    ex = [t[3] for t in sc[:k]]
    info = dict(shared_targets=[t[0] for t in sc[:k]], sim=[round(t[1], 3) for t in sc[:k]])
    return "\n\nSolved examples (training questions most similar to this one):\n" + "\n\n".join(r["messages"][1]["content"].split("\n\nAnswer")[0] + f"\nAnswer: {LET[r['gold']]}" for r in ex), info
S = [x for x in json.load(open(H + "suite.json")) if x["core"] and x["set"] in ("ukb_test_within", "ukb_test_cross")]
out = []; full = collections.Counter()
for x in S:
    txt, info = retrieve(x)
    for ent in x["meta"].get("pid"), x["meta"].get("pid_b"): assert ent is None or ent not in TRAIN_ENT, "test entity in training"
    full[(x["set"], sum(1 for s in info["shared_targets"] if s == (2 if x["set"].endswith("within") else 1)))] += 1
    y = dict(x); y["messages"] = [{"role": "system", "content": x["messages"][0]["content"] + RULE + txt}, x["messages"][1]]; out.append(y)
p = H + "suite_retr.json"; json.dump(out, open(p, "w")); os.chmod(p, 0o600)
L = [len(y["messages"][0]["content"]) + len(y["messages"][1]["content"]) for y in out]
print(len(out), "items | prompt chars median", sorted(L)[len(L) // 2], "max", max(L))
for st in ("ukb_test_within", "ukb_test_cross"):
    tot = sum(v for (s, _), v in full.items() if s == st); print(st, "examples with the same target(s):", {k: v for (s, k), v in sorted(full.items()) if s == st}, "of", tot)
