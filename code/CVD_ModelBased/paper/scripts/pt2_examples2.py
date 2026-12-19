#!/usr/bin/env python3
"""Concrete worked examples for the project site, the example figure and for reporting: real test questions with the cohort's own estimates behind the answer and what each model said.
Every example is drawn by a fixed seed from a stated pool (never hand-picked; one independent random stream per example, so adding an example does not change the others) and the
size of the pool and of the opposite pool is reported next to it. Every text field is written in Chinese (`zh`, `options`, `truth`, `clues`, `name`, `value`) and in English (`en`, `*_en`).
  comparison   untrained wrong -> all-designs model right, one per family (C2D, C2B, B2C, R2B; both estimates shown) + one genetics question
  lost         one comparison the untrained model had right and the trained model gets wrong
  single       single-effect questions, one direction and one size question
  forms        a single-effect question: comparison-only model vs the model that also practised single-effect questions, with how often each picks the third option
  number       numeric answers before / after against the estimate
  list         three-of-ten with the true effect of every option
  multi        multi-fact question with the truth of every candidate, and one written check table that was fitted to a wrong answer
  rl           comparisons answered from two numbers: shares of right / tie / wrong for the start, the supervised continuations and the RL runs; one tie RL breaks the right way and one it breaks the wrong way
  variety      a B2C question the C2D-only model gets wrong and the seven-family model gets right (and the count of the reverse)
Reads questions, released estimates (aggregates) and stored model outputs only. Usage: python pt2_examples2.py <paper dir>  ->  <paper dir>/generated/examples2.json"""
import json, os, sys, random, math, re
import numpy as np
W = "/path/to/workspace/rwe_ukb_expansion_20261130/"; DS = W + "downstream/"; GZ = W + "graded/"; CZ = W + "compose/"; OUT = sys.argv[1].rstrip("/") + "/generated/"
sys.path.insert(0, GZ); sys.path.insert(0, CZ); import gcommon as C, kcommon as KC
def pick(tag, pool): return random.Random("20261203|" + tag).choice(list(pool))
T2 = json.load(open("/path/to/workspace/CVD_ModelBased/discovery/out/rl/table2.json")); CELL = {c["cid"]: c for c in json.load(open(GZ + "cells.json"))}
# ---------------------------------------------------------------- display names in the two languages
ZH = {"angina": "心绞痛", "asthma": "哮喘", "cataract": "白内障", "copd": "慢阻肺", "diabetic_eye_disease": "糖尿病眼病", "irritable_bowel": "肠易激综合征", "ischaemic_heart_disease": "缺血性心脏病", "kidney_stones": "肾结石", "myocardial_infarction": "心肌梗死",
      "peptic_ulcer": "消化性溃疡", "pulmonary_embolism": "肺栓塞", "reflux_disease": "胃食管反流病", "rheumatoid_arthritis": "类风湿关节炎", "skin_cancer_nonmelanoma": "非黑色素瘤皮肤癌", "type1_diabetes": "1 型糖尿病", "type2_diabetes": "2 型糖尿病",
      "varicose_veins": "静脉曲张", "venous_thromboembolism": "静脉血栓栓塞", "vertigo": "眩晕", "af": "房颤", "any_cancer": "任何癌症", "bipolar_disorder": "双相障碍", "cardiomyopathy": "心肌病", "cirrhosis": "肝硬化", "death": "死亡", "depression": "抑郁",
      "gallstones": "胆结石", "gi_bleeding": "消化道出血", "gout": "痛风", "heart_failure": "心力衰竭", "hf": "心力衰竭", "hyperparathyroidism": "甲状旁腺功能亢进", "hypertension": "高血压", "hypothyroidism": "甲状腺功能减退", "inflammatory_bowel_disease": "炎症性肠病",
      "ischaemic_stroke": "缺血性卒中", "kidney_cancer": "肾癌", "mace": "主要心血管事件", "mood_disorders": "情绪障碍", "obesity": "肥胖", "oesophageal_cancer": "食管癌", "osteoporosis": "骨质疏松", "pancreatic_cancer": "胰腺癌",
      "peripheral_neuropathy_diabetic": "糖尿病周围神经病变", "pneumonia": "肺炎", "prostate_cancer": "前列腺癌", "prostatic_hyperplasia": "前列腺增生", "retinal_vascular_occlusion": "视网膜血管阻塞", "sleep_apnoea": "睡眠呼吸暂停",
      "substance_use_disorder": "物质使用障碍", "tia": "短暂性脑缺血发作", "tinnitus": "耳鸣", "tobacco_use_disorder": "烟草使用障碍", "endometriosis": "子宫内膜异位症", "chronic_kidney_disease": "慢性肾病", "atrial_fibrillation": "房颤",
      "apob": "ApoB", "bmi": "BMI", "crp": "CRP", "egfr": "eGFR", "glucose": "血糖", "hba1c": "HbA1c", "hdl": "HDL 胆固醇", "ldl": "LDL 胆固醇", "lpa": "Lp(a)", "sbp": "收缩压", "dbp": "舒张压", "tg": "甘油三酯", "weight": "体重",
      "alpha_blocker": "α 受体阻滞剂", "antiepileptic": "抗癫痫药", "benzodiazepine_z": "苯二氮䓬类 / Z 类药", "ezetimibe": "依折麦布", "fibrate": "贝特类", "finasteride": "非那雄胺", "gabapentinoid": "加巴喷丁类", "nitrate": "硝酸酯类",
      "nsaid": "非甾体抗炎药", "opioid": "阿片类", "orlistat": "奥利司他", "ppi": "质子泵抑制剂", "statin": "他汀"}
EN = {"copd": "COPD", "irritable_bowel": "irritable bowel syndrome", "skin_cancer_nonmelanoma": "non-melanoma skin cancer", "type1_diabetes": "type 1 diabetes", "type2_diabetes": "type 2 diabetes", "af": "atrial fibrillation", "gi_bleeding": "gastrointestinal bleeding",
      "hf": "heart failure", "mace": "major cardiovascular events", "peripheral_neuropathy_diabetic": "diabetic peripheral neuropathy", "tia": "transient ischaemic attack", "apob": "ApoB", "bmi": "BMI", "crp": "CRP", "egfr": "eGFR", "hba1c": "HbA1c",
      "hdl": "HDL cholesterol", "ldl": "LDL cholesterol", "lpa": "Lp(a)", "sbp": "systolic blood pressure", "dbp": "diastolic blood pressure", "tg": "triglycerides", "alpha_blocker": "alpha blockers", "antiepileptic": "antiepileptic drugs",
      "benzodiazepine_z": "benzodiazepines / Z-drugs", "fibrate": "fibrates", "gabapentinoid": "gabapentinoids", "nitrate": "nitrates", "nsaid": "NSAIDs", "opioid": "opioids", "ppi": "proton pump inhibitors", "statin": "statins"}
def zh(n): n = str(n); return (zh(n[:-8]) + "的年变化趋势") if n.endswith("_pslope6") else ZH.get(n, n.replace("_", " "))
def en(n): n = str(n); return ("yearly trend of " + en(n[:-8])) if n.endswith("_pslope6") else EN.get(n, n.replace("_", " "))
NM = {"zh": zh, "en": en}; NONE = {"zh": "无明显差别", "en": "no clear difference"}
def sp(t): return re.sub(r"([A-Za-z0-9)])([一-鿿])", r"\1 \2", re.sub(r"([一-鿿])([A-Za-z0-9(])", r"\1 \2", t))
def cap(t): return t[:1].upper() + t[1:]
def ent(pid): return T2[pid]["entity"]
def user(x): return [m["content"] for m in x["messages"] if m["role"] == "user"][-1]
# ---------------------------------------------------------------- values and paraphrases in the two languages
RATIO = {"zh": {"C2D": "发病率比", "B2C": "每高 1 个标准差的风险比"}, "en": {"C2D": "rate ratio", "B2C": "hazard ratio per SD"}}; SD = {"zh": " 个标准差", "en": " SD"}
def val(cid, l="zh"): c = CELL[cid]; return f"{RATIO[l][c['fam']]} {math.exp(c['d']):.2f}" if c["fam"] in RATIO[l] else f"{c['d']:+.2f}{SD[l]}"
def vnum(cid): c = CELL[cid]; return round(math.exp(c["d"]), 4) if c["fam"] in RATIO["en"] else round(c["d"], 4)
def gd(pid, t): c = [c for c in T2[pid]["cands"] if c["fam"] == "G2B" and c["target"] == t]; return c[0]["d"] if c else None
def gval(pid, t, l="zh"): d = gd(pid, t); return None if d is None else (f"每个等位基因 {d:+.3f} 个标准差" if l == "zh" else f"{d:+.3f} SD per allele")
QW = {"zh": {"C2D": "基线时已经有{e}的人，和没有的人相比：之后新诊断{a}，还是新诊断{b}，发病率比离 1 更远？", "C2B": "有{e}病史的人和没有的人相比：{a}和{b}，哪个指标差得更多？",
             "B2C": "对于之后新诊断{e}：基线的{a}和{b}，哪个预测力更强（每高 1 个标准差的风险比离 1 更远）？", "R2B": "首次开始用{e}的人，和匹配的未用药者相比：{a}和{b}，哪个指标在用药后变化更大？", "G2B": "基因变异 {e} 每多一个等位基因：对{a}还是对{b}的影响更大？"},
      "en": {"C2D": "People who already had {e} at baseline, compared with people who had not: is the rate ratio further from 1 for a new diagnosis of {a} or of {b}?", "C2B": "People with a history of {e}, compared with people without: which differs more, {a} or {b}?",
             "B2C": "For a later new diagnosis of {e}: which baseline biomarker predicts it more strongly, {a} or {b} (hazard ratio per SD further from 1)?", "R2B": "First-time starters of {e}, compared with matched people who did not start: which changes more after the first prescription, {a} or {b}?",
             "G2B": "Each extra allele of the variant {e}: is the effect larger on {a} or on {b}?"}}
QX = {"zh": {"C2D": "之后新诊断{t}：既往有{a}的人，还是既往有{b}的人，发病率比离 1 更远？", "C2B": "{t}这个指标：在有{a}病史的人里，还是在有{b}病史的人里，和无病史者差得更多？",
             "B2C": "基线{t}每高 1 个标准差：对之后新诊断{a}，还是新诊断{b}，预测力更强？", "R2B": "{t}这个指标：首次开始用{a}后，还是首次开始用{b}后，变化更大？"},
      "en": {"C2D": "New diagnosis of {t}: is the rate ratio further from 1 in people with prior {a} or in people with prior {b}?", "C2B": "{t}: is the difference against people without the condition larger in people with a history of {a} or of {b}?",
             "B2C": "Baseline {t}, per SD higher: does it predict a new diagnosis of {a} or of {b} more strongly?", "R2B": "{t}: is the change larger after starting {a} or after starting {b}?"}}
QN = {"zh": {"C2D": "基线时已有{e}的人，和没有的人相比，之后新诊断{t}的发病率比是多少？", "C2B": "有{e}病史的人，{t}比没有病史的人高或低多少（标准差单位）？", "B2C": "基线{t}每高 1 个标准差，之后新诊断{e}的风险比是多少？", "R2B": "首次开始用{e}后，相对匹配的未用药者，{t}变化多少（标准差单位）？"},
      "en": {"C2D": "People who already had {e} at baseline, compared with people who had not: what is the rate ratio for a new diagnosis of {t}?", "C2B": "People with a history of {e}: by how much is {t} higher or lower than in people without it (in SD)?",
             "B2C": "Per SD higher baseline {t}: what is the hazard ratio for a new diagnosis of {e}?", "R2B": "After starting {e}, relative to matched people who did not start: by how much does {t} change (in SD)?"}}
QS = {"zh": {"C2D": "基线时已有{e}的人，之后新诊断{t}的发病率，和没有{e}的人相比属于哪一档？", "C2B": "有{e}病史的人，{t}比没有病史的人更高还是更低（至少差 0.08 个标准差才算）？"},
      "en": {"C2D": "People who already had {e} at baseline: how does the rate of a new diagnosis of {t} compare with people without {e}?", "C2B": "People with a history of {e}: is {t} higher or lower than in people without it (at least 0.08 SD either way)?"}}
SO = {"zh": {"C2D": ["高出两倍以上", "升高但不到两倍", "没有明显升高"], "C2B": ["更高", "更低", "无明显差别"]}, "en": {"C2D": ["more than twice as high", "raised, but less than twice as high", "not clearly raised"], "C2B": ["higher", "lower", "no clear difference"]}}
QL = {"zh": {"C2D": "基线时已有{e}的人和没有的人相比，下面十个新诊断里，哪三个的发病率比离 1 最远？", "C2B": "有{e}病史的人和没有的人相比，下面十个指标里哪三个差得最多？", "B2C": "对于之后新诊断{e}，下面十个基线指标里哪三个预测力最强？", "R2B": "首次开始用{e}后，相对匹配的未用药者，下面十个指标里哪三个变化最大？"},
      "en": {"C2D": "People who already had {e} at baseline, compared with people who had not: for which three of the ten new diagnoses below is the rate ratio furthest from 1?", "C2B": "People with a history of {e}, compared with people without: which three of the ten measurements below differ most?",
             "B2C": "For a later new diagnosis of {e}: which three of the ten baseline biomarkers below predict it most strongly?", "R2B": "After starting {e}, relative to matched people who did not start: which three of the ten measurements below change most?"}}
CL = {"zh": {"C2D": ["新诊断{t}的发病率高出两倍以上", "新诊断{t}的发病率升高但不到两倍", "新诊断{t}的发病率没有明显升高"], "C2B": ["{t}更高", "{t}更低", "{t}没有明显差别"], "B2C": ["基线{t}越高，之后得这个病的越多", "基线{t}越高，之后得这个病的越少", "基线{t}和之后得这个病没有明显关系"]},
      "en": {"C2D": ["the rate of a new diagnosis of {t} is more than twice as high", "the rate of a new diagnosis of {t} is raised, but less than twice as high", "the rate of a new diagnosis of {t} is not clearly raised"], "C2B": ["higher {t}", "lower {t}", "no clear difference in {t}"],
             "B2C": ["higher baseline {t} goes with more new diagnoses of the condition", "higher baseline {t} goes with fewer new diagnoses of the condition", "no clear relation between baseline {t} and new diagnoses of the condition"]}}
FB = {"zh": ["{t}（第 1 类）", "{t}（第 2 类）", "{t}（第 3 类）"], "en": ["{t} (class 1)", "{t} (class 2)", "{t} (class 3)"]}
def fill(l, tpl, **k): s = tpl.format(**{a: NM[l](b) for a, b in k.items()}); return s if l == "zh" else cap(s)
def q_cmp(l, fam, form, ca, cb): return fill(l, QW[l].get(fam, ""), e=ca["entity"], a=ca["target"], b=cb["target"]) if form == "within" else fill(l, QX[l].get(fam, ""), t=ca["target"], a=ca["entity"], b=cb["entity"])
def clue(l, k): return fill(l, CL[l].get(k[0], FB[l])[k[2]], t=k[1])
def cmp_fields(fam, form, a, b):   # everything about one pair of released cells, in both languages
    ca, cb = CELL[a], CELL[b]; na, nb = (ca["target"], cb["target"]) if form == "within" else (ca["entity"], cb["entity"]); sub = ca["entity"] if form == "within" else ca["target"]
    return dict(family=fam, form=form, zh=q_cmp("zh", fam, form, ca, cb), en=q_cmp("en", fam, form, ca, cb), subject=zh(sub), subject_en=en(sub), options=[zh(na), zh(nb), NONE["zh"]], options_en=[en(na), en(nb), NONE["en"]],
                truth=[val(a), val(b)], truth_en=[val(a, "en"), val(b, "en")], truth_num=[vnum(a), vnum(b)], scale="ratio" if fam in RATIO["en"] else "sd"), na, nb
L = "ABCDEFGHIJ"; EX = {}
# ---------------------------------------------------------------- comparison (letters): untrained vs all-designs model, with both estimates
S = {x["id"]: x for x in json.load(open(DS + "suite.json"))}
def letters(a): d = json.load(open(DS + f"out/{a}.json")); return dict(zip(d["ids"], d["pred"])), dict(zip(d["ids"], d["s0"]))
PB, _ = letters("base"); PA, _ = letters("sft_alld"); GB = json.load(open(GZ + "out/base.json")); GA = json.load(open(GZ + "out/alld.json")); DER = GA["derived"]
def aligned(x, na, nb, gold): o = dict(re.findall(r"^([AB])\. (\S+)$", user(x), re.M)); return o.get("A") == na and o.get("B") == nb and x["gold"] == gold
def said(R, cid): return R["replies"].get("num|" + cid, "").strip()[:20]
def cmp_row(d, form, x, i, pool):
    f, na, nb = cmp_fields(d["fam"], form, d["a"], d["b"]); assert aligned(x, na, nb, d["gold"]), i
    return dict(f, question=user(x), gold=L[d["gold"]], before=L[PB[i]], after=L[PA[i]], number_before=[said(GB, d["a"]), said(GB, d["b"])], number_after=[said(GA, d["a"]), said(GA, d["b"])], pool=pool)
EX["comparison"] = []
for fam, form in (("C2D", "within"), ("C2B", "cross"), ("B2C", "within"), ("R2B", "within")):
    pool = [d for d in DER if d["fam"] == fam and d["form"] == form and d["a"] in CELL and d["b"] in CELL and f"ukb|test|{form}|{d['qid']}" in PB]; fix = [d for d in pool if PB[f"ukb|test|{form}|{d['qid']}"] != d["gold"] and PA[f"ukb|test|{form}|{d['qid']}"] == d["gold"]]
    lost = [d for d in pool if PB[f"ukb|test|{form}|{d['qid']}"] == d["gold"] and PA[f"ukb|test|{form}|{d['qid']}"] != d["gold"]]; d = pick(f"cmp|{fam}|{form}", fix); i = f"ukb|test|{form}|{d['qid']}"
    EX["comparison"].append(cmp_row(d, form, S[i], i, dict(questions=len(pool), wrong_to_right=len(fix), right_to_wrong=len(lost))))
gq = [x for x in S.values() if x["set"] == "ukb_test_within" and x["meta"]["family"] == "G2B" and x["id"] in PB]; fix = [x for x in gq if PB[x["id"]] != x["gold"] and PA[x["id"]] == x["gold"]]; lost = [x for x in gq if PB[x["id"]] == x["gold"] and PA[x["id"]] != x["gold"]]; x = pick("cmp|G2B", fix); m = x["meta"]; e_ = ent(m["pid"])
EX["comparison"].append(dict(family="G2B", form="within", question=user(x), zh=fill("zh", QW["zh"]["G2B"], e=e_, a=m["a"], b=m["b"]), en=fill("en", QW["en"]["G2B"], e=e_, a=m["a"], b=m["b"]), subject=e_, subject_en=e_, options=[zh(m["a"]), zh(m["b"]), NONE["zh"]], options_en=[en(m["a"]), en(m["b"]), NONE["en"]],
                             truth=[gval(m["pid"], m["a"]), gval(m["pid"], m["b"])], truth_en=[gval(m["pid"], m["a"], "en"), gval(m["pid"], m["b"], "en")], gold=L[x["gold"]], before=L[PB[x["id"]]], after=L[PA[x["id"]]], pool=dict(questions=len(gq), wrong_to_right=len(fix), right_to_wrong=len(lost))))
pool = [d for d in DER if d["fam"] == "C2D" and d["form"] == "within" and d["a"] in CELL and d["b"] in CELL and f"ukb|test|within|{d['qid']}" in PB]; lost = [d for d in pool if PB[f"ukb|test|within|{d['qid']}"] == d["gold"] and PA[f"ukb|test|within|{d['qid']}"] != d["gold"]]; fixn = sum(1 for d in pool if PB[f"ukb|test|within|{d['qid']}"] != d["gold"] and PA[f"ukb|test|within|{d['qid']}"] == d["gold"])
d = pick("lost", lost); i = f"ukb|test|within|{d['qid']}"; EX["lost"] = [cmp_row(d, "within", S[i], i, dict(questions=len(pool), wrong_to_right=fixn, right_to_wrong=len(lost)))]
# ---------------------------------------------------------------- single effect
E = [x for x in json.load(open(DS + "suite_eff.json")) if x["set"] == "eff_test"]
def effp(a): d = json.load(open(DS + f"out/eff_{a}.json")); return dict(zip(d["ids"], d["pred"]))
def eff_fields(fam, x):
    m = x["meta"]; e = ent(m["pid"]); d = m["eff"][0]; r = fam in RATIO["en"]
    return dict(family=fam, question=user(x), zh=fill("zh", QS["zh"][fam], e=e, t=m["target"]), en=fill("en", QS["en"][fam], e=e, t=m["target"]), options=SO["zh"][fam], options_en=SO["en"][fam],
                truth=(f"发病率比 {math.exp(d):.2f}" if r else f"{d:+.2f} 个标准差"), truth_en=(f"rate ratio {math.exp(d):.2f}" if r else f"{d:+.2f} SD"), gold=L[x["gold"]])
EB, EA = effp("base"), effp("sft_alld"); EX["single"] = []
for fam in ("C2D", "C2B"):
    pool = [x for x in E if x["meta"]["family"] == fam]; fix = [x for x in pool if EB[x["id"]] != x["gold"] and EA[x["id"]] == x["gold"]]; lost = [x for x in pool if EB[x["id"]] == x["gold"] and EA[x["id"]] != x["gold"]]; x = pick("single|" + fam, fix)
    EX["single"].append(dict(eff_fields(fam, x), before=L[EB[x["id"]]], after=L[EA[x["id"]]], pool=dict(questions=len(pool), wrong_to_right=len(fix), right_to_wrong=len(lost))))
EC, EM = effp("div_F_WX"), effp("div_F_WXE"); pool = [x for x in E if x["meta"]["family"] == "C2D"]; fix = [x for x in pool if EC[x["id"]] != x["gold"] and EM[x["id"]] == x["gold"]]; lost = [x for x in pool if EC[x["id"]] == x["gold"] and EM[x["id"]] != x["gold"]]; x = pick("forms", fix)
share = lambda P, k: round(100 * sum(1 for y in E if P[y["id"]] == k) / len(E), 1)
EX["forms"] = [dict(eff_fields("C2D", x), untrained=L[EB[x["id"]]], comparison_only=L[EC[x["id"]]], mixed=L[EM[x["id"]]], pool=dict(questions=len(pool), wrong_to_right=len(fix), right_to_wrong=len(lost)),
                    third_option_share=dict(n=len(E), truth=share({y["id"]: y["gold"] for y in E}, 2), untrained=share(EB, 2), comparison_only=share(EC, 2), mixed=share(EM, 2),
                                            comparison_only_runs=[share(effp(a), 2) for a in ("div_F_WX", "div_F_WX_r1", "div_K7_all", "div_K7_all_r1", "div_K7_all_r2") if os.path.exists(DS + f"out/eff_{a}.json")], mixed_runs=[share(effp(a), 2) for a in ("div_F_WXE", "div_F_WXE_r1") if os.path.exists(DS + f"out/eff_{a}.json")]))]
# ---------------------------------------------------------------- numbers
NUM = json.load(open(GZ + "num_test.json")); EX["number"] = []
def ns(R, r): return 100 * (C.score_num(R["replies"][r["id"]], r["gold"], r["fam"], r["scale"]) or 0.0)
for fam in ("C2D", "R2B"):
    pool = [r for r in NUM if r["fam"] == fam]; fix = [r for r in pool if ns(GB, r) < 50 <= ns(GA, r)]; lost = [r for r in pool if ns(GA, r) < 50 <= ns(GB, r)]; r = pick("number|" + fam, fix); e = ent(r["pid"]); tv = (lambda v: f"{math.exp(v):.2f}") if r["scale"] == "ratio" else (lambda v: f"{v:+.2f}")
    EX["number"].append(dict(family=fam, question=user(r), zh=fill("zh", QN["zh"][fam], e=e, t=r["target"]), en=fill("en", QN["en"][fam], e=e, t=r["target"]), truth=tv(r["gold"]), typical=tv(r["typical"]), before=GB["replies"][r["id"]].strip()[:20], after=GA["replies"][r["id"]].strip()[:20],
                             score_before=round(ns(GB, r)), score_after=round(ns(GA, r)), pool=dict(questions=len(pool), wrong_to_right=len(fix), right_to_wrong=len(lost))))
# ---------------------------------------------------------------- list
LST = json.load(open(GZ + "list_test.json")); ls = lambda R, r: 100 * (C.score_list(R["replies"][r["id"]], r["gains"], r["best"]) or 0.0); fix = [r for r in LST if ls(GB, r) < 80 <= ls(GA, r)]; lost = [r for r in LST if ls(GA, r) < 80 <= ls(GB, r)]; r = pick("list", fix)
opts = re.findall(r"^([A-J])\. (\S+)$", user(r), re.M); assert len(opts) == 10; cid = lambda n: f"{r['pid']}|{r['fam']}|{n}"
EX["list"] = [dict(family=r["fam"], question=user(r), zh=fill("zh", QL["zh"][r["fam"]], e=ent(r["pid"])), en=fill("en", QL["en"][r["fam"]], e=ent(r["pid"])),
                   options=[dict(letter=a, name=zh(n), name_en=en(n), value=(val(cid(n)) if cid(n) in CELL else None), value_en=(val(cid(n), "en") if cid(n) in CELL else None), effect=round(g, 3), best=(k in r["best"])) for k, ((a, n), g) in enumerate(zip(opts, r["gains"]))],
                   gold=", ".join(L[i] for i in sorted(r["best"])), before=GB["replies"][r["id"]].strip()[:20], after=GA["replies"][r["id"]].strip()[:20], score_before=round(ls(GB, r)), score_after=round(ls(GA, r)), pool=dict(questions=len(LST), wrong_to_right=len(fix), right_to_wrong=len(lost)))]
# ---------------------------------------------------------------- multi-fact: a direct-answer example and one check table fitted to a wrong answer
M = [x for x in json.load(open(CZ + "match_suite.json")) if x["set"] == "match_test"]
def mp(a): d = json.load(open(DS + f"out/match_{a}.json")); return dict(zip(d["ids"], d["pred"]))
MB, MA = mp("base"), mp("sft_alld")
def mrow(x): m = x["meta"]; return dict(question=user(x), clues=[clue("zh", k) for k in m["clues"]], clues_en=[clue("en", k) for k in m["clues"]], candidates=[dict(letter=L[i], name=zh(ent(p)), name_en=en(ent(p)), fits=[int(t == k[2]) for t, k in zip(tr, m["clues"])]) for i, (p, tr) in enumerate(zip(m["cand"], m["truth"]))], gold=L[x["gold"]])
pool = [x for x in M if x["meta"]["c"] >= 2 and x["meta"]["m"] >= 3]; fix = [x for x in pool if MB[x["id"]] != x["gold"] and MA[x["id"]] == x["gold"]]; lost = [x for x in pool if MB[x["id"]] == x["gold"] and MA[x["id"]] != x["gold"]]; x = pick("multi", fix)
EX["multi"] = [dict(mrow(x), kind="direct", before=L[MB[x["id"]]], after=L[MA[x["id"]]], pool=dict(questions=len(pool), wrong_to_right=len(fix), right_to_wrong=len(lost)))]
K = json.load(open(CZ + "out/ksft.json")); KT = dict(zip(K["ids"], K["text"])); fitted = []
for x in pool:
    ans, tb = KC.parse(KT[x["id"]], x["meta"]["m"], x["meta"]["c"])
    if ans is not None and ans != x["gold"] and all(v == 1 for v in tb[ans]) and not all(KC.gold_table(x["meta"])[ans]): fitted.append((x, ans))
wrong = sum(1 for x in pool if (KC.parse(KT[x["id"]], x["meta"]["m"], x["meta"]["c"])[0] not in (None, x["gold"]))); x, ans = pick("check", fitted)
EX["multi"].append(dict(mrow(x), kind="check_table", written=KT[x["id"]], chosen=L[ans], pool=dict(questions=len(pool), wrong_answers=wrong, wrong_with_all_yes_row=len(fitted))))
# ---------------------------------------------------------------- RL: ordering from two numbers. ok = 1 right order, 0.5 the two numbers are equal (tie), 0 wrong order.
# What RL changes is the share of ties; examples are pairs every supervised continuation leaves tied, drawn once from those every RL run orders correctly and once from those every RL run orders wrongly.
RLN = ["fx_rl_s0", "fx_rl_s1", "fx_rl_s2"]; SUN = ["fx_sup_s0", "fx_sup_s1", "fx_sup_s2"]; R = {a: json.load(open(GZ + f"out/{a}.json")) for a in RLN + SUN + ["sft_all2"]}
ok = {a: np.array([d["ok"] for d in R[a]["derived"]]) for a in R}; base_ = R["sft_all2"]["derived"]; has = np.array([d["a"] in CELL and d["b"] in CELL for d in base_])
sh = lambda names: {k: round(100 * float(np.mean([(ok[a] == v).mean() for a in names])), 1) for k, v in (("right", 1), ("tie", 0.5), ("wrong", 0))}
su_tie = np.all([ok[a] == 0.5 for a in SUN], 0); rl_r = np.all([ok[a] == 1 for a in RLN], 0); rl_w = np.all([ok[a] == 0 for a in RLN], 0); rlm = np.mean([ok[a] for a in RLN], 0); sum_ = np.mean([ok[a] for a in SUN], 0)
def rlrow(k):
    d = base_[k]; f, na, nb = cmp_fields(d["fam"], d["form"], d["a"], d["b"]); f["options"], f["options_en"] = f["options"][:2], f["options_en"][:2]
    return dict(f, gold=L[d["gold"]], start=[said(R["sft_all2"], d["a"]), said(R["sft_all2"], d["b"])], supervised=[[said(R[a], d["a"]), said(R[a], d["b"])] for a in SUN], rl=[[said(R[a], d["a"]), said(R[a], d["b"])] for a in RLN])
good = np.where(su_tie & rl_r & has)[0]; bad = np.where(su_tie & rl_w & has)[0]
EX["rl"] = dict(n=int(len(base_)), shares=dict(start=sh(["sft_all2"]), supervised=sh(SUN), rl=sh(RLN)), score=dict(start=round(100 * float(ok["sft_all2"].mean()), 1), supervised=round(100 * float(sum_.mean()), 1), rl=round(100 * float(rlm.mean()), 1)),
                per_question=dict(rl_higher=int((rlm > sum_).sum()), supervised_higher=int((rlm < sum_).sum()), equal=int((rlm == sum_).sum())),
                tie_pool=dict(all_supervised_tie=int((su_tie & has).sum()), all_rl_right=int(len(good)), all_rl_wrong=int(len(bad))), tie_to_right=rlrow(int(pick("rl|right", good))), tie_to_wrong=rlrow(int(pick("rl|wrong", bad))))
# ---------------------------------------------------------------- variety: a B2C question, C2D-only model vs seven-family model (forced choice)
_, S1 = letters("div_K1_C2D"); _, S7 = letters("div_K7_all"); _, S0 = letters("base"); fc = lambda Sc, x: int(np.argmax(Sc[x["id"]][:2]))
pool = [x for x in S.values() if x["set"] == "ukb_test_within" and x["meta"]["family"] == "B2C" and x["gold"] != 2 and x["id"] in S1 and x["id"] in S7]; fix = [x for x in pool if fc(S1, x) != x["gold"] and fc(S7, x) == x["gold"]]
lost = [x for x in pool if fc(S1, x) == x["gold"] and fc(S7, x) != x["gold"]]; x = pick("variety", fix); m = x["meta"]; ca_, cb_ = f"{m['pid']}|B2C|{m['a']}", f"{m['pid']}|B2C|{m['b']}"; e_ = ent(m["pid"]); both = ca_ in CELL and cb_ in CELL
EX["variety"] = [dict(family="B2C", question=user(x), zh=fill("zh", QW["zh"]["B2C"], e=e_, a=m["a"], b=m["b"]), en=fill("en", QW["en"]["B2C"], e=e_, a=m["a"], b=m["b"]), options=[zh(m["a"]), zh(m["b"])], options_en=[en(m["a"]), en(m["b"])],
                      truth=([val(ca_), val(cb_)] if both else None), truth_en=([val(ca_, "en"), val(cb_, "en")] if both else None), gold=L[x["gold"]], untrained=L[fc(S0, x)], one_family=L[fc(S1, x)], seven_families=L[fc(S7, x)],
                      pool=dict(questions=len(pool), one_wrong_seven_right=len(fix), one_right_seven_wrong=len(lost)))]
# ---------------------------------------------------------------- contrast pairs (downstream/d26_examples.py): one question, two unseen entities, opposite verified answers
# The pairs are drawn there by rule (pool shuffled with seed 0, first pair of each family; 'after' needs both seeds); nothing is chosen here.
CE = json.load(open(DS + "out/contrast_examples.json"))
ZH.update({"blood_cancer": "血液肿瘤", "bronchiectasis": "支气管扩张", "epilepsy": "癫痫", "multiple_sclerosis": "多发性硬化", "breast_cancer": "乳腺癌", "urinary_tract_infection": "尿路感染", "polyneuropathy": "多发性神经病", "back_pain": "背痛",
           "inguinal_hernia": "腹股沟疝", "bladder_cancer": "膀胱癌", "electrolyte_disorder": "电解质紊乱", "obstructive_uropathy": "梗阻性尿路病", "conduction_disorder": "心脏传导障碍",
           "Nephritis; nephrosis; renal sclerosis": "肾炎、肾病、肾硬化", "Spinal stenosis": "椎管狭窄", "Renal failure": "肾衰竭", "Retention of urine": "尿潴留", "Nephritis and nephropathy without mention of glomerulonephritis": "肾炎和肾病（未提及肾小球肾炎）",
           "Urinary incontinence": "尿失禁", "Hypertension": "高血压", "Dementias": "痴呆", "Cancer of liver and intrahepatic bile duct": "肝及肝内胆管癌", "Peripheral vascular disease, unspecified": "外周血管病（未特指）",
           "Protein-calorie malnutrition": "蛋白质-能量营养不良", "Chronic liver disease and cirrhosis": "慢性肝病和肝硬化", "Pancreatic cancer": "胰腺癌", "Chronic renal failure [CKD]": "慢性肾衰竭（CKD）",
           "Other symptoms/disorders or the urinary system": "泌尿系统其他症状或疾病", "Respiratory failure": "呼吸衰竭"})
RATIO_M = {"zh": {"COM": "比值比", "CRS": "发病率比", "MRT": "死亡风险比"}, "en": {"COM": "odds ratio", "CRS": "rate ratio", "MRT": "risk ratio of death"}}
MW = {"zh": {"COM": "首次住院就诊时记录了{e}的人，和没有记录的人相比：同一次就诊记录的{a}和{b}，哪个和它的关联更强（比值比离 1 更远）？", "CRS": "首次就诊时记录了{e}的人，和没有记录的人相比：之后新诊断{a}，还是新诊断{b}，发病率比离 1 更远？"},
      "en": {"COM": "Patients with {e} recorded at their first hospital encounter, compared with patients without it: which condition recorded at the same encounter is tied to it more strongly, {a} or {b} (odds ratio further from 1)?",
             "CRS": "Patients with {e} recorded at their first encounter, compared with patients without it: is the rate ratio further from 1 for a later new diagnosis of {a} or of {b}?"}}
MX = {"zh": {"CRS": "之后的就诊中新诊断{t}：首次就诊时有{a}的人，还是有{b}的人，发病率比离 1 更远？", "MRT": "首次就诊后一年内死亡：有{a}的人，还是有{b}的人，死亡风险比离 1 更远？"},
      "en": {"CRS": "New diagnosis of {t} at a later encounter: is the rate ratio further from 1 in patients with {a} at the first encounter or in patients with {b}?", "MRT": "Death within one year of the first encounter: is the risk ratio further from 1 in patients with {a} or in patients with {b}?"}}
def ctp_q(l, q, mimic):
    a, b = q["options"][:2]; k = dict(e=q["subject"], a=a, b=b) if q["form"] == "within" else dict(t=q["subject"], a=a, b=b)
    return fill(l, ((MW if q["form"] == "within" else MX) if mimic else (QW if q["form"] == "within" else QX))[l][q["family"]], **k)
def ctp_val(l, q, d, mimic):
    if mimic: return f"{RATIO_M[l][q['family']]} {math.exp(d):.2f}"
    return f"{RATIO[l][q['family']]} {math.exp(d):.2f}" if q["family"] in RATIO[l] else f"{d:+.2f}{SD[l]}"
EX["contrast"] = []
for co, exs in CE["C"].items():
    mimic = co.startswith("MIMIC"); P_ = CE["B"][co]["pairs"]
    for e in exs:
        qs = []
        for q in e["questions"]:
            assert q["options"][2] == "no clear difference", q["id"]
            qs.append(dict(question=user(S[q["id"]]), zh=ctp_q("zh", q, mimic), en=ctp_q("en", q, mimic), subject=zh(q["subject"]), subject_en=en(q["subject"]),
                           options=[zh(q["options"][0]), zh(q["options"][1]), NONE["zh"]], options_en=[en(q["options"][0]), en(q["options"][1]), NONE["en"]], truth=[ctp_val("zh", q, d, mimic) for d in q["eff"]], truth_en=[ctp_val("en", q, d, mimic) for d in q["eff"]],
                           gold=L[q["gold_index"]], answers={a: L[i] for a, i in q["answer_index"].items()})); assert S[q["id"]]["gold"] == q["gold_index"] and f"A. {q['options'][0]}\n" in qs[-1]["question"], q["id"]
        tr = [dict(name=NONE["zh"] if t == "no clear difference" else zh(t), name_en=NONE["en"] if t == "no clear difference" else en(t), n=len(v), entities=[zh(x) for x in v], entities_en=[en(x) for x in v]) for t, v in sorted(e.get("training_same_pattern", {}).items(), key=lambda kv: -len(kv[1]))]
        EX["contrast"].append(dict(set=co, cohort="mimic" if mimic else "ukb", pool=e["pool"], family=e["questions"][0]["family"], form=e["questions"][0]["form"], questions=qs, training=tr, has_training="training_same_pattern" in e,
                                   pools=dict(pairs=sum(P_.values()), won=P_.get("gained", 0), lost=P_.get("lost", 0))))
def fix_zh(o):   # a space between Chinese and Latin text in the Chinese fields
    if isinstance(o, dict): return {k: (sp(v) if k in ("zh", "name", "subject") and isinstance(v, str) else [sp(c) for c in v] if k in ("clues", "options") and v and isinstance(v[0], str) else fix_zh(v)) for k, v in o.items()}
    return [fix_zh(v) for v in o] if isinstance(o, list) else o
EX = fix_zh(EX); json.dump(EX, open(OUT + "examples2.json", "w"), indent=1, ensure_ascii=False)
for k, v in EX.items(): print(k, [e["pool"] for e in v] if isinstance(v, list) else {a: b for a, b in v.items() if a not in ("tie_to_right", "tie_to_wrong")})
