#!/usr/bin/env python3
"""Population-specific transfer (review memo 2026-12-08, item 2.5): the same questions answered by two populations.
The All of Us export (CVD_ModelBased/allofus/import_20261210, stage p1 of aou_two_papers) holds the UK Biobank comparison banks re-estimated in All of Us
with the same 168 entities, the same splits, the same verdict rule and word-for-word the same question text. Questions present in both banks have identical
prompts; only the verified answer can differ.

Training (paired): every TRAIN-split question present in both banks (within, cross, effect modification v1 + v2), once with the UK Biobank answer (P_UKB) and once
with the All of Us answer (P_AOU). Same prompts, same order, same size; the two files differ only in the answers where the cohorts disagree.
Label control: P_AOU_shf / P_UKB_shf = the same rows with answers shuffled inside each family x form (answer shares kept, entity link broken).
Test suite (suite_popspec.json): every TEST-split question present in both banks (unseen entities), gold = All of Us answer, meta.ukb_gold = UK Biobank answer;
plus every All of Us test question of the three forms (sets aou1_*), gold = All of Us answer.
No patient data: question text and verified answers only.
2026-12-12 (audit R02): meta keeps BOTH endpoints of two-entity questions (pid_b, cluster_b) and meta.clusters = the distinct related-entity clusters of the question,
so that t61 can resample every cluster a question depends on. Question ids, messages, gold and the training files are unchanged (asserted against the previous suite).
Usage: python t60_build_popspec.py  ->  train/P_{UKB,AOU}[_shf].json, suite_popspec.json, out/popspec_build.json"""
import json, os, sys, random, collections, hashlib
B = "/path/to/workspace/rwe_ukb_expansion_20261130/downstream/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"
A = "/path/to/workspace/CVD_ModelBased/allofus/import_20261210/aou_two_papers_export/p1/"
sys.path.insert(0, D + "kgx"); import kgenv as K
FILES = [("within", "out/rl/judge_questions.json", "judge_questions.json"), ("cross", "out/rl/judge_questions_x.json", "judge_questions_x.json"),
         ("sub", "out/subgroup/questions.json", "em_questions_subgroup.json"), ("sub", "out/subgroup_v2/questions.json", "em_questions_subgroup_v2.json")]
LET = "ABC"
def msgs(q): return K.prompt(q, "none")
def ends(q):
    """both endpoints and the distinct clusters of a question (an entity without a cluster is its own cluster)"""
    cs = [str(q.get("cluster") or q["pid"])] + ([str(q.get("cluster_b") or q["pid_b"])] if q.get("pid_b") else [])
    return dict(pid=q["pid"], cluster=q.get("cluster"), pid_b=q.get("pid_b"), cluster_b=q.get("cluster_b"), clusters=list(dict.fromkeys(cs)))
OLD = {x["id"]: x for x in json.load(open(B + "suite_popspec.json"))} if os.path.exists(B + "suite_popspec.json") else None
train = {"ukb": [], "aou": []}; suite = []; stats = collections.OrderedDict()
for form, fu, fa in FILES:
    U = {q["qid"]: q for q in json.load(open(D + fu))}; Aq = {q["qid"]: q for q in json.load(open(A + fa))}
    tag = form + ("" if form != "sub" else ("1" if "v2" not in fu else "2"))
    for qid in sorted(set(U) & set(Aq)):
        u, a = U[qid], Aq[qid]
        assert u["question"] == a["question"] and u["options"] == a["options"] and u["split"] == a["split"], qid
        if u["split"] == "train":
            for coh, q in (("ukb", u), ("aou", a)):
                train[coh].append(dict(id=f"ps|{tag}|{qid}", cohort=coh, qid=qid, family=q["fam"], form=form, gold=q["gold"], source_split="train",
                                       messages=msgs(q) + [{"role": "assistant", "content": LET[q["gold"]]}]))
        elif u["split"] == "test":
            suite.append(dict(id=f"ps|{tag}|{qid}", set=f"ps_{form}", messages=msgs(a), n_opt=3, gold=int(a["gold"]), swap=True, core=True,
                              meta=dict(family=a["fam"], ukb_gold=int(u["gold"]), aou_gold=int(a["gold"]), mod=a.get("mod"), **ends(a))))
    for q in Aq.values():
        if q["split"] == "test": suite.append(dict(id=f"aou1|{tag}|{q['qid']}", set=f"aou1_{form}", messages=msgs(q), n_opt=3, gold=int(q["gold"]), swap=True, core=True,
                                                    meta=dict(family=q["fam"], in_ukb=q["qid"] in U, ukb_gold=int(U[q["qid"]]["gold"]) if q["qid"] in U else None, **ends(q))))
    sh = [q for q in set(U) & set(Aq)]
    stats[tag] = {sp: dict(shared=sum(U[i]["split"] == sp for i in sh), disagree=sum(U[i]["split"] == sp and U[i]["gold"] != Aq[i]["gold"] for i in sh)) for sp in ("train", "val", "test")}
assert [r["id"] for r in train["ukb"]] == [r["id"] for r in train["aou"]]
order = list(range(len(train["ukb"]))); random.Random(0).shuffle(order)
def shuffled(rows, seed):
    """answers permuted inside each family x form; answer shares per family x form unchanged"""
    rows = [dict(r, messages=[dict(m) for m in r["messages"]]) for r in rows]; g = collections.defaultdict(list)
    for i, r in enumerate(rows): g[(r["family"], r["form"])].append(i)
    rnd = random.Random(seed)
    for ix in g.values():
        lab = [rows[i]["gold"] for i in ix]; rnd.shuffle(lab)
        for i, l in zip(ix, lab): rows[i]["gold"] = l; rows[i]["messages"][-1]["content"] = LET[l]
    return rows
os.makedirs(B + "train", exist_ok=True)
for coh in ("ukb", "aou"):
    rows = [train[coh][i] for i in order]
    json.dump(rows, open(B + f"train/P_{coh.upper()}.json", "w")); json.dump(shuffled(rows, "shf|" + coh), open(B + f"train/P_{coh.upper()}_shf.json", "w"))
assert len({x["id"] for x in suite}) == len(suite)
if OLD is not None:          # the evaluations in out/ps_*.json were made on the previous suite: nothing a model saw may change
    assert [x["id"] for x in suite] == list(OLD), "suite order or ids changed"
    for x in suite:
        o = OLD[x["id"]]; assert x["messages"] == o["messages"] and x["gold"] == o["gold"] and x["set"] == o["set"] and x["meta"].get("ukb_gold") == o["meta"].get("ukb_gold"), x["id"]
json.dump(suite, open(B + "suite_popspec.json", "w"))
diff_train = sum(u["gold"] != a["gold"] for u, a in zip(train["ukb"], train["aou"]))
info = dict(train_rows=len(train["ukb"]), train_rows_answer_differs=diff_train, by_form={t: dict(collections.Counter(r["form"] for r in train["ukb"]))[t] for t in ("within", "cross", "sub")},
            train_gold_shares={c: dict(collections.Counter(r["gold"] for r in train[c])) for c in train}, shared=stats,
            suite=dict(collections.Counter(x["set"] for x in suite)), suite_two_cluster_questions=dict(collections.Counter(x["set"] for x in suite if len(x["meta"]["clusters"]) == 2)), suite_disagree=dict(collections.Counter(x["set"] for x in suite if x["set"].startswith("ps_") and x["meta"]["ukb_gold"] != x["gold"])),
            sha256={f: hashlib.sha256(open(B + f, "rb").read()).hexdigest()[:16] for f in ("train/P_UKB.json", "train/P_AOU.json", "suite_popspec.json")})
json.dump(info, open(B + "out/popspec_build.json", "w"), indent=1); print(json.dumps(info, indent=1))
