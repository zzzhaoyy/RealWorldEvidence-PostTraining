#!/usr/bin/env python3
"""Drug-discovery benchmark suite (2026-12-17, request: run every obtainable drug-discovery benchmark with the untrained model and the post-trained ones).
Reads the raw public downloads of fetch_raw.sh (data only, nothing of theirs is executed) and three local sets, and writes one list of items:
  mode 'letter'  the answer is one of 'labels'; the evaluator reads the next-token score of each label (no generation). gold = index into labels.
  mode 'gen'     greedy generation of at most max_new tokens, scored by the named scorer of db_score.py (the benchmark's own deterministic rule).
Each benchmark keeps its own prompt text; the only addition is one closing line that fixes the answer format for the letter read-out.
Sampling: at most CAP items per task (seed = task name), except CT Open, FrontierDrugBench and the prospective trial set, which are run in full.
Left out, with the reason, in SKIPPED (written to out/suite_info.json).
Usage: python build_suite.py  ->  suite_drugbench.json, out/suite_info.json"""
import json, os, re, random, csv, glob, collections, itertools, pickle, sys, hashlib
import pandas as pd, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; R = H + "raw/"; CAP = 300; S = []; SKIPPED = {}
LET = "ABCDEFGHIJ"; YN = ["Yes", "No"]
def clip(s, n):
    s = str(s); return s if len(s) <= n else s[:int(n * 0.8)] + "\n[...]\n" + s[-int(n * 0.2):]
def pick(L, n, key):
    L = list(L); return L if len(L) <= n else random.Random(key).sample(L, n)
def add(bench, task, uid, user, mode="letter", labels=None, gold=None, scorer="acc", meta=None, max_new=0):
    assert mode in ("letter", "gen"); assert mode == "gen" or (labels and 0 <= gold < len(labels) and len({l[0] for l in labels}) == len(labels)), (bench, task, labels, gold)
    S.append(dict(id=f"{bench}|{task}|{uid}", bench=bench, task=task, mode=mode, user=user, labels=labels, gold=gold, scorer=scorer, meta=meta or {}, max_new=max_new))
def mc(question, options, tail="Reply with ONLY the option letter."):
    return question.rstrip() + "\n\nOptions:\n" + "\n".join(f"{LET[i]}. {o}" for i, o in enumerate(options)) + "\n\n" + tail

# ---------------------------------------------------------------- 1. FrontierDrugBench (arXiv 2612.06918): the tasks with a deterministic single-case scorer
def fdb():
    T = R + "frontierdrugbench/x/FrontierDrugBench-main/benchmark/tasks/"; kinds = collections.Counter(); skip = collections.Counter()
    for t in sorted(os.listdir(T)):
        p = T + t
        if not os.path.exists(p + "/instruction.md"): continue
        ins = open(p + "/instruction.md", errors="replace").read(); cat = (re.search(r'category: "([^"]+)"', ins) or [0, "?"])[1]
        af = p + "/tests/answer.json"
        if not os.path.exists(af): skip[(cat, "structure or design task, no single answer file")] += 1; continue
        a = json.load(open(af)); sp = a.get("scoring") if isinstance(a.get("scoring"), dict) else {}; k = sp.get("type")
        body = ins.split("---", 2)[2].strip() if ins.startswith("---") else ins; body = re.sub(r"^# Prompt\s*", "", body).strip(); m = dict(category=cat, kind=k)
        if k == "option_letter": o = sp["options"]; add("FrontierDrugBench", cat + "/mcq", t, body + "\n\nReply with ONLY the option letter.", labels=o, gold=o.index(str(a["answer"]).strip()), meta=m)
        elif k == "label_exact":
            lab = [str(x) for x in sp["labels"]]; g = a["answer"]["label"] if isinstance(a["answer"], dict) else a["answer"]
            add("FrontierDrugBench", cat + "/trial-match", t, body + "\n\nReply with ONLY the label digit (0, 1 or 2).", labels=lab, gold=lab.index(str(g)), meta=m)
        elif k in ("option_set", "ranking_concordant", "top_k_overlap", "numeric_gaussian"):
            add("FrontierDrugBench", cat + "/" + dict(option_set="option-set", ranking_concordant="ranking", top_k_overlap="top-k", numeric_gaussian="numeric")[k], t, body, mode="gen", gold=dict(answer=a["answer"], spec=sp), scorer="fdb_" + k, meta=m, max_new=96)
        elif k == "binary_accuracy": add("FrontierDrugBench", "Live/binary-forecast", t, body, mode="gen", gold=dict(truth=int(a["truth"])), scorer="fdb_binary", meta=m, max_new=24)
        else: skip[(cat, str(k) + " (structure prediction, antibody / peptide / LNP design, mixed JSON, rubric judged by an LLM, or quantile forecast)")] += 1; continue
        kinds[(cat, k)] += 1
    SKIPPED["FrontierDrugBench"] = {f"{c}: {r}": n for (c, r), n in skip.items()}; print("FDB", dict(kinds), "skipped", sum(skip.values()))

# ---------------------------------------------------------------- 2. CT Open (arXiv 2604.16742): both test windows in full, prompt of c16_openmodel_prospective.py
def ctopen():
    C = "/path/to/cli_helpers/ctopen/"; Q = pd.read_parquet(C + "c02c_features.parquet"); Q = Q[Q.split != "Train"]
    raw = {s: pickle.load(open(R + f"ctopen/x/CT_Open-main/datasets/{s}.pickle", "rb")) for s in Q.split.unique()}      # scanned with pickletools: no GLOBAL opcode, data only
    for r in Q.itertuples():
        v = raw[r.split][(r.nct, r.om)]; opts = v["question_list_of_lists"][int(r.qi)]; enr = np.expm1(r.t_enroll) if np.isfinite(r.t_enroll) else float("nan")
        arms = "; ".join(f"[{x['type']}] {x['label']}: {', '.join(x.get('interventionNames', []))}" for x in v["arms"])
        u = (f"You are an expert in clinical trials. Predict the outcome of this trial from its registration before results are known.\nTitle: {v['brief_title']}\nPhase: {r.t_phase}. Planned enrollment: {enr:.0f}.\nArms: {arms}\n"
             f"Outcome measure: {r.measure}\nDescription: {str(r.description)[:300]}\nTime frame: {r.timeFrame}\nQuestion options:\n" + "\n".join(f"{i + 1}. {o}" for i, o in enumerate(opts)) + "\nWhich option is most likely correct? Answer with the option number only.")
        add("CT Open", f"{r.split}/{r.cat}", f"{r.nct}|{hashlib.md5(str(r.om).encode()).hexdigest()[:8]}|{r.qi}", u, labels=["1", "2", "3"][:len(opts)], gold=int(r.ans_idx), meta=dict(split=r.split, cat=r.cat, nct=r.nct, cluster=r.nct))

# ---------------------------------------------------------------- 3. Prospective trial set (ours, 2026-10-20): results posted after the release of Qwen2.5, prompt of p05_openmodel.py
def prospective():
    Q = pd.read_parquet("/path/to/cli_helpers/prospective_qwen/p02b_labeled.parquet"); Q = Q[Q.label >= 0]
    for r in Q.itertuples():
        enr = f"{int(r.enrollment)}" if pd.notna(r.enrollment) else "not stated"
        o1 = f"The study arm {r.exp_label} has achieved statistically significant improvements over the study arm {r.cmp_label} with respect to this specific endpoint."
        o2 = f"The study arm {r.exp_label} has not achieved statistically significant improvements over the study arm {r.cmp_label} with respect to this specific endpoint, either because of no statistical effect or worse effect."
        u = (f"You are an expert in clinical trials. Predict the outcome of this trial from its registration before results are known.\nTitle: {r.title}\nPhase: {r.phase}. Enrollment: {enr}. Conditions: {r.conditions}\nArms: {r.arms_text}\n"
             f"Outcome measure: {r.outcome_measure}\nDescription: {str(r.outcome_description)[:300]}\nTime frame: {r.outcome_timeframe}\nQuestion options:\n1. {o1}\n2. {o2}\nWhich option is most likely correct? Answer with the option number only.")
        add("Prospective trials (ours)", "primary" if r.outcome_role == "primary" else "secondary", r.qid, u, labels=["1", "2"], gold=0 if r.label == 1 else 1, meta=dict(nct=r.nct, cluster=r.nct, pos=0, cardiometabolic=bool(r.cm_concept), cmp=r.cmp_type))

# ---------------------------------------------------------------- 4. TrialBench (repackaged as chat prompts, araag2/TrialBench)
def trialbench():
    for f in sorted(glob.glob(R + "trialbench/*_conversational_classification/test-*.parquet")):
        t = f.split("/")[-2].replace("_conversational_classification", ""); d = pd.read_parquet(f)
        if t == "trial_duration_prediction": SKIPPED.setdefault("TrialBench", {})[t] = "regression target in years"; continue
        labs = sorted(d.Label.astype(str).str.strip().unique()); rows = pick(list(d.itertuples()), CAP, "tb" + t)
        for r in rows:
            u = clip(r.prompt[0]["content"], 12000); g = str(r.Label).strip()
            if set(labs) == {"Yes", "No"}: add("TrialBench", t, r.id, u + "\n\nReply with ONLY one word: Yes or No.", labels=YN, gold=YN.index(g), meta=dict(pos=0, cluster=r.id))
            else: add("TrialBench", t, r.id, mc(u, labs), labels=list(LET[:len(labs)]), gold=labs.index(g), meta=dict(cluster=r.id, classes=labs))

# ---------------------------------------------------------------- 5. TrialPanorama benchmark
def trialpanorama():
    P = R + "trialpanorama/"
    for t in ("arm_design", "eligibility_criteria_design", "endpoint_design", "evidence_summary"):
        L = [json.loads(l) for l in open(P + t + "/test.jsonl")]
        for x in pick(L, CAP, "tp" + t):
            ks = sorted(x["options"]); add("TrialPanorama", t, x["id"], mc(clip(x["question"], 14000), [clip(x["options"][k], 2500) for k in ks]), labels=list(LET[:len(ks)]), gold=ks.index(x["answer"]), meta=dict(cluster=str(x.get("trial_id") or x.get("pmid"))))
    L = [json.loads(l) for l in open(P + "trial_completion_assessment/test.jsonl")]; out = collections.Counter(x["labels"]["outcome"] for x in L); assert set(out) <= {"complete", "terminate"}, out
    for x in pick(L, CAP, "tpcomp"):
        ctx = "\n".join(f"{c.get('type')}: {clip(json.dumps({k: v for k, v in c.items() if k != 'type'}, ensure_ascii=False), 3000)}" for c in x["context"])
        u = "A clinical trial is described below.\n" + "\n".join(f"{k}: {v}" for k, v in x["inputs"].items() if v is not None) + "\n" + clip(ctx, 9000) + "\n\nWill this trial run to completion, or will it be terminated early?"
        add("TrialPanorama", "trial_completion_assessment", x["metadata"]["study_nctid"], mc(u, ["It will be completed.", "It will be terminated early."]), labels=["A", "B"], gold=0 if x["labels"]["outcome"] == "complete" else 1, meta=dict(pos=1, cluster=x["metadata"]["study_nctid"]))
    L = [json.loads(l) for l in open(P + "sample_size_estimation/test.jsonl")]
    for x in pick(L, 200, "tpss"):
        add("TrialPanorama", "sample_size_estimation", x["id"], clip(x["question"], 9000) + "\n\nReply with ONLY the total number of participants as an integer.", mode="gen", gold=float(x["answer"]), scorer="sample_size", meta=dict(cluster=x["trial_id"]), max_new=12)
    SKIPPED["TrialPanorama"] = {"study_search, study_screening": "retrieval over a literature corpus"}

# ---------------------------------------------------------------- 6. HINT / TOP trial outcome benchmark (Fu et al. 2022)
def hint():
    for ph in ("I", "II", "III"):
        d = pd.read_csv(R + f"hint/x/clinical-trial-outcome-prediction-main/data/phase_{ph}_test.csv")
        for r in pick(list(d.itertuples()), CAP, "hint" + ph):
            u = (f"A phase {ph} clinical trial is described below.\nConditions: {r.diseases}\nDrugs: {r.drugs}\nEligibility criteria:\n{clip(r.criteria, 3500)}\n\n"
                 "Will this trial succeed, meaning that it completes and meets its primary endpoint?\n\nReply with ONLY one word: Yes or No.")
            add("HINT", f"phase_{ph}", r.nctid, u, labels=YN, gold=0 if int(r.label) == 1 else 1, meta=dict(pos=0, cluster=r.nctid))

# ---------------------------------------------------------------- 7. CT-ADE (system organ class level): one organ class per sampled trial arm
def ctade():
    d = pd.read_csv(R + "ctade/test.csv"); lc = [c for c in d.columns if c.startswith("label_")]; rng = random.Random("ctade")
    for r in pick(list(d.itertuples(index=False)), 400, "ctade"):
        row = dict(zip(d.columns, r))
        pos = [c for c in lc if float(row[c]) == 1.0]; neg = [c for c in lc if float(row[c]) == 0.0]
        c = rng.choice(pos) if pos and (not neg or rng.random() < 0.5) else rng.choice(neg)
        u = (f"A clinical trial arm is described below.\nPhase: {row['phase']}. Sex: {row['gender']}. Age groups: {row['age']}. Healthy volunteers: {row['healthy_volunteers']}. Participants at risk: {row['ade_num_at_risk']}.\n"
             f"Drug: {row['intervention_name']} (ATC {row['atc_code']})\nArm: {clip(row['group_description'], 800)}\nEligibility criteria:\n{clip(row['eligibility_criteria'], 3000)}\n\n"
             f"Were adverse events in the system organ class \"{c[6:]}\" reported for this arm?\n\nReply with ONLY one word: Yes or No.")
        add("CT-ADE", "organ-class", row["group_id"] + "|" + c[6:20], u, labels=YN, gold=0 if c in pos else 1, meta=dict(pos=0, cluster=row["nctid"], soc=c[6:]))

# ---------------------------------------------------------------- 8. SafeDrug (NeurIPS 2026): test split of each task where the file has one
def safedrug():
    B = R + "safedrug_small/x/data/"; N = 200
    def test_rows(f, n, key):
        res = []; k = 0; rng = random.Random(key)
        for l in open(B + f, errors="replace"):
            if '"split": "test"' not in l: continue
            k += 1
            if len(res) < n: res.append(l)
            else:
                j = rng.randrange(k)
                if j < n: res[j] = l
        return [json.loads(l) for l in res]
    single = dict(sider_risk=("ade_risk_prediction/sider/sider_risk_dataset.jsonl", "ABCDE"), offsides_risk=("ade_risk_prediction/offsides/offsides_risk_dataset.jsonl", None), ddi_type=("ddi_prediction/ddi_prediction.jsonl", "ABCDE"),
                  ddi_severity=("ddi_risk_prediction/ddi_risk_prediction.jsonl", None), polypharmacy_severity_3_drugs=("multiple_drug_prediction/ddi_risk_prediction/3_drug.jsonl", "12"))
    for t, (f, labs) in single.items():
        L = test_rows(f, N, "sd" + t); labs = labs or "".join(sorted({str(x["answer"]).strip() for x in L}))
        for x in L:
            g = str(x["answer"]).strip()
            if g in labs: add("SafeDrug", t, x["instance_id"], x["prompt"], labels=list(labs), gold=labs.index(g))
    for t, f in dict(ade_child="ade_prediction/ade_prediction_age/child.jsonl", ade_adult="ade_prediction/ade_prediction_age/adult.jsonl", ade_older_adult="ade_prediction/ade_prediction_age/older_adult.jsonl",
                     ade_overall="ade_prediction/ade_prediction_overall/ADE_prediction_Overallperformance.jsonl").items():
        for x in test_rows(f, N, "sd" + t): add("SafeDrug", t, x["instance_id"], x["prompt"], mode="gen", gold=sorted(re.findall(r"[A-F]", str(x["answer"]))), scorer="letter_set", max_new=16)
    L = json.load(open(B + "substitution_prediction/substitution_prediction/drug_replace_mcq_test.json"))
    for x in pick(L, N, "sdsub"):
        a = x["Answer"] if isinstance(x["Answer"], dict) else json.loads(x["Answer"]); labs = re.findall(r"^([A-J])\. ", x["Question"], re.M)
        add("SafeDrug", "drug_substitution", x["id"], x["Question"] + "\n\n" + x["Instruction"] + " Reply with ONLY the option letter.", labels=labs, gold=labs.index(a["label"]))
    L = json.load(open(B + "mechanism_prediction/mechanism_prediction/mechanism_explanation_test_with_steps.json"))
    for x in pick(L, N, "sdmech"):
        m = re.search(r"\[([a-z_, ]+)\]", x["question"]); cls = [c.strip() for c in m.group(1).split(",")] if m else []
        if not cls or x["answer"] not in cls or len(cls) > 26: continue
        q = x["question"][:m.start()].rstrip(" :(\n") + "."; q = re.sub(r"From the list, provide only the likely mechanism \(matching one of the given mechanisms\)\.?$", "Which mechanism is the most likely?", q.strip())
        add("SafeDrug", "ddi_mechanism", x["id"], q + "\n\nOptions:\n" + "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(cls)) + "\n\nReply with ONLY the option letter.", labels=[chr(65 + i) for i in range(len(cls))], gold=cls.index(x["answer"]), meta=dict(classes=len(cls)))
    for l in open(B + "splits_clean/splits_clean/ddi_agent_eval_test.jsonl"):
        x = json.loads(l); mi = x["model_input"]; o = mi.get("options") or []
        if x.get("task_format") != "classification" or not 2 <= len(o) <= 8: continue
        ids = [str(z["id"]) for z in o]
        if str(x["label"]) not in ids: continue
        add("SafeDrug", "agent_eval/" + x["task_name"], x["id"], mc(mi.get("question") or mi.get("query"), [z["text"] for z in o]), labels=list(LET[:len(o)]), gold=ids.index(str(x["label"])))
    SKIPPED["SafeDrug"] = {"two-drug type and severity files beyond 200 sampled test rows, polypharmacy with 4 to 10 drugs, free-text agent tasks": "sampled or not automatically scorable"}

# ---------------------------------------------------------------- 9. Therapeutics Data Commons in the TxGemma prompt form (compsciencelab/tdc_txgemma_dataset)
def tdc():
    d = pd.read_parquet(R + "tdc_txgemma/test.parquet")
    for ds, g in d.groupby("dataset"):
        for r in pick(list(g.itertuples()), 100, "tdc" + ds):
            add("TDC (TxGemma prompts)", ds, r.id, r.problem + "\n\nReply with ONLY one word: Yes or No.", labels=YN, gold=YN.index(r.solution), meta=dict(pos=0, group=r.task))

# ---------------------------------------------------------------- 10. LAB-Bench (public subsets that need no figure, table or supplement file)
def labbench():
    for t, n in (("LitQA2", 999), ("DbQA", CAP), ("SeqQA", 200), ("ProtocolQA", 999), ("CloningScenarios", 999)):
        d = pd.read_parquet(R + f"labbench/{t}/train-00000-of-00001.parquet")
        for r in pick(list(d.itertuples()), n, "lb" + t):
            o = [str(r.ideal)] + [str(x) for x in list(r.distractors)]; o = o[:10]; rng = random.Random(str(r.id)); idx = list(range(len(o))); rng.shuffle(idx); o2 = [o[i] for i in idx]
            q = (f"Protocol:\n{clip(r.protocol, 9000)}\n\n" if t == "ProtocolQA" else "") + clip(r.question, 9000)
            add("LAB-Bench", t, str(r.id), mc(q, o2), labels=list(LET[:len(o2)]), gold=idx.index(0), meta=dict(subtask=r.subtask))
    SKIPPED["LAB-Bench"] = {"FigQA, TableQA, SuppQA": "need images or supplementary files", "note": "the official 'insufficient information' option is not added"}

# ---------------------------------------------------------------- 11. SciKnowEval: the molecule and protein property tasks
def sciknoweval():
    want = {"mol_toxicity_prediction", "molecular_property_prediction", "proteotoxicity_prediction", "protein_function_prediction"}; G = collections.defaultdict(list)
    for l in open(R + "sciknoweval/data/v2/sciknoweval_test_v2.jsonl"):
        x = json.loads(l); t = x["details"]["task"]
        if t in want and x["type"] in ("mcq-4-choices", "mcq-2-choices", "true_or_false"): G[(t, x["type"])].append(x)
    for (t, ty), L in sorted(G.items()):
        for i, x in enumerate(pick(L, 150, "ske" + t + ty)):
            pr = x["prompt"]["default"] if isinstance(x["prompt"], dict) else str(x["prompt"])
            if ty == "true_or_false":
                ans = str(x.get("answer", "")).strip().lower()
                if ans not in ("yes", "no"): continue
                add("SciKnowEval", f"{t}/{ty}", f"{t}|{ty}|{i}", pr + "\n\n" + clip(x["question"], 6000) + "\n\nReply with ONLY one word: Yes or No.", labels=YN, gold=0 if ans == "yes" else 1, meta=dict(pos=0)); continue
            labs = x["choices"]["label"]; txt = x["choices"]["text"]
            if x["answerKey"] not in labs: continue
            add("SciKnowEval", f"{t}/{ty}", f"{t}|{ty}|{i}", pr + "\n\n" + clip(x["question"], 6000) + "\n\n" + "\n".join(f"{a}. {b}" for a, b in zip(labs, txt)) + "\n\nReply with ONLY the option letter.", labels=list(labs), gold=labs.index(x["answerKey"]))

# ---------------------------------------------------------------- 12. CARDBiomedBench: the questions whose reference answer starts with Yes or No (the others need the benchmark's LLM judge)
def card():
    d = pd.read_csv(R + "cardbiomed/data/test.csv"); a = d.answer.astype(str).str.strip(); d = d[a.str.match(r"^(Yes|No)\b", case=False)]
    for r in pick(list(d.itertuples()), 500, "card"):
        add("CARDBiomedBench", "yes-no/" + r.bio_category.split(";")[0].strip(), r.uuid, r.question + "\n\nReply with ONLY one word: Yes or No.", labels=YN, gold=0 if str(r.answer).strip().lower().startswith("yes") else 1, meta=dict(pos=0, cluster=r.template_uuid))
    SKIPPED["CARDBiomedBench"] = {"7,680 of 10,148 test questions": "free-text reference answers scored by the benchmark's LLM judge"}

for f in (fdb, ctopen, prospective, trialbench, trialpanorama, hint, ctade, safedrug, tdc, labbench, sciknoweval, card):
    n0 = len(S); f(); print(f.__name__, len(S) - n0, flush=True)
assert len({x["id"] for x in S}) == len(S), [k for k, v in collections.Counter(x["id"] for x in S).items() if v > 1][:5]
SKIPPED["not obtainable or not run"] = {"RWE-bench (arXiv 2603.22767)": "data not released", "CURE-Bench": "distributed through a competition site that needs an account", "arXiv 2612.18692 (registered trial analyses)": "labels are public, prompts are not",
                                         "OwkinZero benchmarks": "no public copy found", "DrugTargetWorld": "synthetic biobank, excluded by the no-synthetic-data rule", "ChemBench, Mol-Instructions": "general chemistry"}
info = dict(items=len(S), by_bench={}, skipped=SKIPPED)
for b in dict.fromkeys(x["bench"] for x in S):
    X = [x for x in S if x["bench"] == b]; tasks = collections.Counter(x["task"] for x in X); L = sorted(len(x["user"]) for x in X)
    info["by_bench"][b] = dict(n=len(X), letter=sum(x["mode"] == "letter" for x in X), gen=sum(x["mode"] == "gen" for x in X), tasks=dict(tasks), chars_median=L[len(L) // 2], chars_p95=L[int(len(L) * 0.95)], chars_max=L[-1])
    print(f"{b}: {len(X)} items ({info['by_bench'][b]['letter']} letter, {info['by_bench'][b]['gen']} gen), {len(tasks)} tasks, prompt chars median {L[len(L) // 2]} / p95 {L[int(len(L) * 0.95)]} / max {L[-1]}")
os.makedirs(H + "out", exist_ok=True); json.dump(S, open(H + "suite_drugbench.json", "w")); json.dump(info, open(H + "out/suite_info.json", "w"), indent=1); print("TOTAL", len(S))
