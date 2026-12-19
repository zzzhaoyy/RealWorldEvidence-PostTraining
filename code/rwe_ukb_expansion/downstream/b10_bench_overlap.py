#!/usr/bin/env python3
"""Do general medical benchmarks ask about what the cohort training covers? (2026-12-17; descriptive, not pre-registered.)
For every MedQA / MedMCQA / PubMedQA question of suite.json: which of OUR entities does its text mention (question, options and, for PubMedQA, the abstract)?
  TRAIN  at least one of the 93 UK Biobank training entities (60 conditions, 24 drug classes, 9 variants): the subjects of the training questions
  OTHER  none of those, but a validation or test entity, another outcome of the effect tables, or one of the measurements
  NONE   nothing of ours
  PAIR   an entity and a target between which the cohort has an estimated effect (a relation the data can speak about); PAIRTRAIN with a training entity
Matching is by a list of surface forms per entity (ALIAS below: the variable name with spaces, clinical synonyms, member drugs of a class, gene symbols). Abbreviations in
capitals are matched with case. A mention says the entity occurs in the text, not that the question tests what the cohort measured.
Then accuracy before and after training by group (paired bootstrap over questions, 2,000 draws) and the letters the models choose.
Output: out/b_bench_overlap.json. Usage: python b10_bench_overlap.py"""
import json, os, re, collections, numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"
T2 = json.load(open(D + "out/rl/table2.json")); G = json.load(open(D + "out/rl/grid.json")); S = [x for x in json.load(open(H + "suite.json")) if x["set"] in ("medqa", "medmcqa", "pubmedqa")]
A = lambda s: [w.strip() for w in s.split(";") if w.strip()]
ALIAS = {  # ---- conditions
 "acute_kidney_injury": "acute kidney injury;acute renal failure;acute kidney failure;AKI", "alcohol_disorder": "alcohol use disorder;alcoholism;alcohol dependence;alcohol abuse;alcoholic", "anaemia": "anemia;anaemia;anemic",
 "anxiety": "anxiety;panic disorder", "aortic_aneurysm": "aortic aneurysm", "aortic_stenosis": "aortic stenosis", "atrial_fibrillation": "atrial fibrillation;atrial flutter", "back_pain": "back pain;lumbago;sciatica",
 "bladder_cancer": "bladder cancer;bladder carcinoma;urothelial carcinoma;transitional cell carcinoma", "blood_cancer": "leukemia;leukaemia;lymphoma;myeloma", "breast_cancer": "breast cancer;breast carcinoma;carcinoma of the breast",
 "bronchiectasis": "bronchiectasis", "carpal_tunnel": "carpal tunnel", "cellulitis": "cellulitis", "chronic_kidney_disease": "chronic kidney disease;chronic renal failure;chronic renal disease;end-stage renal disease;CKD;ESRD",
 "coeliac_disease": "celiac;coeliac", "colorectal_cancer": "colorectal cancer;colon cancer;rectal cancer;colorectal carcinoma;colon carcinoma;carcinoma of the colon", "conduction_disorder": "bundle branch block;conduction disorder;conduction abnormalit;conduction defect",
 "delirium": "delirium", "dementia": "dementia;alzheimer", "diverticular_disease": "diverticulitis;diverticulosis;diverticular", "electrolyte_disorder": "hyponatremia;hypernatremia;hypokalemia;hyperkalemia;hypocalcemia;hypercalcemia;electrolyte disturbance;electrolyte imbalance;electrolyte abnormalit",
 "epilepsy": "epilepsy;epileptic;seizure disorder", "falls_syncope": "syncope;syncopal;recurrent falls", "fatty_liver": "fatty liver;steatohepatitis;hepatic steatosis;NAFLD;NASH", "glaucoma": "glaucoma",
 "haemorrhagic_stroke": "hemorrhagic stroke;haemorrhagic stroke;intracerebral hemorrhage;intracranial hemorrhage", "hearing_loss": "hearing loss;deafness;presbycusis", "heart_block_pacemaker": "heart block;AV block;atrioventricular block;pacemaker",
 "hip_fracture": "hip fracture;femoral neck fracture;fracture of the hip;fracture of the femoral neck", "hyperthyroidism": "hyperthyroidism;thyrotoxicosis;graves disease;graves' disease", "hypotension": "hypotension;hypotensive", "inguinal_hernia": "inguinal hernia",
 "lipid_disorder": "hyperlipidemia;hyperlipidaemia;hypercholesterolemia;dyslipidemia;hypertriglyceridemia", "lung_cancer": "lung cancer;lung carcinoma;carcinoma of the lung;bronchogenic carcinoma;small cell carcinoma of the lung", "macular_degeneration": "macular degeneration",
 "melanoma": "melanoma", "migraine": "migraine", "mitral_valve_disease": "mitral stenosis;mitral regurgitation;mitral valve prolapse;mitral valve disease;mitral insufficiency", "multiple_sclerosis": "multiple sclerosis",
 "obstructive_uropathy": "obstructive uropathy;hydronephrosis;urinary obstruction;urinary tract obstruction;urinary retention", "osteoarthritis": "osteoarthritis;osteoarthrosis;degenerative joint disease", "pancreatitis": "pancreatitis",
 "parkinsons_disease": "parkinson", "pericarditis": "pericarditis", "peripheral_artery_disease": "peripheral artery disease;peripheral arterial disease;peripheral vascular disease;claudication",
 "polymyalgia_giant_cell_arteritis": "polymyalgia;giant cell arteritis;temporal arteritis", "polyneuropathy": "polyneuropathy;peripheral neuropathy", "pressure_ulcer": "pressure ulcer;pressure sore;pressure injury;decubitus;bedsore",
 "psoriasis": "psoriasis;psoriatic", "psychotic_disorders": "psychosis;psychotic;schizophreni;schizoaffective", "pulmonary_fibrosis": "pulmonary fibrosis;interstitial lung disease", "pulmonary_hypertension": "pulmonary hypertension;pulmonary arterial hypertension",
 "restless_legs_or_other_movement": "restless leg;essential tremor;dystonia", "self_harm": "self-harm;self harm;suicide attempt;attempted suicide;suicidal", "sepsis": "sepsis;septic shock;septicemia;septicaemia", "thrombocytopenia": "thrombocytopenia",
 "urinary_incontinence": "urinary incontinence;stress incontinence;urge incontinence", "urinary_tract_infection": "urinary tract infection;cystitis;pyelonephritis;UTI", "vitamin_d_deficiency": "vitamin d deficiency;rickets;osteomalacia",
 "depression": "depression;depressive", "endometriosis": "endometriosis", "gallstones": "gallstone;cholelithiasis;cholecystitis;biliary colic", "gi_bleeding": "gastrointestinal bleed;gastrointestinal hemorrhage;gi bleed;hematemesis;melena;hematochezia",
 "gout": "gout;gouty", "heart_failure": "heart failure;cardiac failure", "hypertension": r"(?<!pulmonary )(?<!portal )(?<!intracranial )(?<!arterial )hypertension;hypertensive", "hypothyroidism": "hypothyroid;hashimoto;myxedema",
 "inflammatory_bowel_disease": "inflammatory bowel disease;crohn;ulcerative colitis;IBD", "ischaemic_stroke": r"ischemic stroke;ischaemic stroke;cerebral infarction;(?<!heat )(?<!hemorrhagic )(?<!haemorrhagic )stroke", "mood_disorders": "bipolar;mania;manic;mood disorder",
 "obesity": "obesity;obese", "osteoporosis": "osteoporosis;osteoporotic", "pneumonia": "pneumonia", "prostate_cancer": "prostate cancer;prostatic carcinoma;carcinoma of the prostate;prostate adenocarcinoma;prostatic adenocarcinoma",
 "prostatic_hyperplasia": "prostatic hyperplasia;benign prostatic;BPH", "sleep_apnoea": "sleep apnea;sleep apnoea", "angina": "angina", "asthma": "asthma", "cataract": "cataract", "copd": "chronic obstructive pulmonary disease;emphysema;chronic bronchitis;COPD",
 "diabetic_eye_disease": "diabetic retinopathy;diabetic macular", "irritable_bowel": "irritable bowel;IBS", "ischaemic_heart_disease": "ischemic heart disease;ischaemic heart disease;coronary artery disease;coronary heart disease",
 "kidney_stones": "kidney stone;nephrolithiasis;renal calcul;urolithiasis;renal stone;ureteral stone;ureteric stone", "myocardial_infarction": "myocardial infarction;heart attack;STEMI;NSTEMI", "peptic_ulcer": "peptic ulcer;duodenal ulcer;gastric ulcer",
 "pulmonary_embolism": "pulmonary embol", "reflux_disease": "gastroesophageal reflux;gastro-oesophageal reflux;reflux disease;reflux esophagitis;GERD", "rheumatoid_arthritis": "rheumatoid arthritis", "skin_cancer_nonmelanoma": "basal cell carcinoma;cutaneous squamous cell;squamous cell carcinoma of the skin",
 "type1_diabetes": "type 1 diabet;type i diabet;insulin-dependent diabet;diabetic ketoacidosis;T1DM", "type2_diabetes": r"type 2 diabet;type ii diabet;non-insulin-dependent diabet;T2DM;(?<!type 1 )(?<!type i )(?<!gestational )diabetes mellitus;(?<!gestational )diabetes(?! insipidus)(?! mellitus)",
 "varicose_veins": "varicose vein;varicosit", "venous_thromboembolism": "deep vein thrombosis;deep venous thrombosis;venous thromboembolism;venous thrombosis;DVT;VTE", "vertigo": "vertigo",
 # ---- other outcomes of the effect tables
 "ankylosing_spondylitis": "ankylosing spondylitis", "any_cancer": "cancer;carcinoma;malignan", "bipolar_disorder": "bipolar", "cardiomyopathy": "cardiomyopathy", "cirrhosis": "cirrhosis;cirrhotic", "eating_disorder": "anorexia nervosa;bulimia;eating disorder",
 "erectile_dysfunction": "erectile dysfunction;impotence", "haemochromatosis": "hemochromatosis;haemochromatosis", "hyperparathyroidism": "hyperparathyroidism", "infective_endocarditis": "endocarditis", "insomnia": "insomnia",
 "kidney_cancer": "renal cell carcinoma;kidney cancer", "liver_cancer": "hepatocellular carcinoma;liver cancer", "lupus": "lupus", "motor_neuron_disease": "motor neuron disease;amyotrophic lateral sclerosis", "oesophageal_cancer": "esophageal cancer;oesophageal cancer;esophageal carcinoma;esophageal adenocarcinoma",
 "ovarian_cancer": "ovarian cancer;ovarian carcinoma", "pancreatic_cancer": "pancreatic cancer;pancreatic carcinoma;pancreatic adenocarcinoma", "peripheral_neuropathy_diabetic": "diabetic neuropathy", "personality_disorder": "personality disorder",
 "retinal_vascular_occlusion": "retinal vein occlusion;retinal artery occlusion", "sarcoidosis": "sarcoidosis", "schizophrenia": "schizophreni", "stomach_cancer": "gastric cancer;stomach cancer;gastric carcinoma;gastric adenocarcinoma", "stress_related_disorder": "post-traumatic stress;posttraumatic stress;adjustment disorder;PTSD",
 "subarachnoid_haemorrhage": "subarachnoid hemorrhage;subarachnoid haemorrhage", "substance_use_disorder": "substance use disorder;substance abuse;drug abuse;drug dependence", "thyroid_cancer": "thyroid cancer;thyroid carcinoma", "tia": "transient ischemic attack;transient ischaemic attack;TIA",
 "tinnitus": "tinnitus", "tobacco_use_disorder": "smoker;smoking;tobacco", "death": "mortality;death", "mace": "major adverse cardiovascular",
 # ---- measurements
 "apob": "apolipoprotein b;apoB", "bmi": "body mass index;BMI", "crp": "c-reactive protein;CRP", "egfr": "glomerular filtration rate;eGFR;GFR", "hba1c": "hba1c;hemoglobin a1c;haemoglobin a1c;glycated hemoglobin;glycosylated hemoglobin",
 "hdl": "HDL;high-density lipoprotein", "ldl": "LDL;low-density lipoprotein", "lpa": "lipoprotein(a);lipoprotein (a);Lp(a)", "sbp": "systolic blood pressure;blood pressure", "tg": "triglyceride", "glucose": "glucose;blood sugar", "weight": "body weight;weight gain;weight loss",
 # ---- drug classes
 "ace_inhibitor": "ace inhibitor;angiotensin-converting enzyme inhibitor;angiotensin converting enzyme inhibitor;lisinopril;enalapril;ramipril;captopril;perindopril;benazepril", "allopurinol": "allopurinol", "aminosalicylate": "mesalamine;mesalazine;sulfasalazine;aminosalicylate",
 "amiodarone": "amiodarone", "antipsychotic": "antipsychotic;neuroleptic;haloperidol;risperidone;olanzapine;quetiapine;clozapine;aripiprazole;chlorpromazine", "arb": "angiotensin receptor blocker;angiotensin ii receptor;losartan;valsartan;candesartan;irbesartan;telmisartan",
 "aspirin": "aspirin;acetylsalicylic acid", "beta_blocker": "beta-blocker;beta blocker;β-blocker;metoprolol;atenolol;propranolol;bisoprolol;carvedilol;labetalol", "bisphosphonate": "bisphosphonate;alendronate;risedronate;zoledron;ibandronate",
 "breast_cancer_endocrine": "tamoxifen;anastrozole;letrozole;exemestane;aromatase inhibitor", "calcium_channel_blocker": "calcium channel blocker;calcium-channel blocker;amlodipine;nifedipine;diltiazem;verapamil;felodipine", "clopidogrel": "clopidogrel", "colchicine": "colchicine",
 "digoxin": "digoxin;digitalis", "dopaminergic": "levodopa;carbidopa;ropinirole;pramipexole;bromocriptine;dopamine agonist", "inhaled_steroid": "inhaled corticosteroid;inhaled steroid;inhaled glucocorticoid;fluticasone;budesonide;beclomethasone",
 "loop_diuretic": "loop diuretic;furosemide;bumetanide;torsemide", "methotrexate": "methotrexate", "nicotine_replacement": "nicotine replacement;nicotine patch;nicotine gum", "oral_steroid": "prednisone;prednisolone;oral corticosteroid;oral steroid;systemic corticosteroid;systemic steroid",
 "spironolactone": "spironolactone", "thiazide": "thiazide;chlorthalidone;indapamide", "tiotropium": "tiotropium", "warfarin": "warfarin;coumadin",
 "antihistamine": "antihistamine;diphenhydramine;cetirizine;loratadine;fexofenadine;chlorpheniramine", "dpp4_inhibitor": "sitagliptin;linagliptin;saxagliptin;gliptin;DPP-4", "glitazone": "pioglitazone;rosiglitazone;thiazolidinedione;glitazone",
 "hrt": "hormone replacement therapy;estrogen replacement;estrogen therapy;HRT", "iron": "iron supplement;ferrous sulfate;oral iron;iron therapy", "levothyroxine": "levothyroxine;thyroxine replacement", "metformin": "metformin",
 "mirtazapine_snri": "mirtazapine;venlafaxine;duloxetine;SNRI", "ssri": "selective serotonin reuptake inhibitor;fluoxetine;sertraline;paroxetine;citalopram;SSRI", "sulfonylurea": "sulfonylurea;glipizide;glyburide;glimepiride;gliclazide;glibenclamide",
 "tricyclic": "tricyclic;amitriptyline;nortriptyline;imipramine", "triptan": "sumatriptan;triptan", "alpha_blocker": "alpha-blocker;alpha blocker;tamsulosin;doxazosin;terazosin;prazosin",
 "antiepileptic": "antiepileptic;anticonvulsant;phenytoin;carbamazepine;valproate;valproic;lamotrigine;levetiracetam;topiramate", "benzodiazepine_z": "benzodiazepine;diazepam;lorazepam;alprazolam;clonazepam;midazolam;zolpidem;zopiclone", "ezetimibe": "ezetimibe",
 "fibrate": "fibrate;gemfibrozil", "finasteride": "finasteride;dutasteride", "gabapentinoid": "gabapentin;pregabalin", "nitrate": "nitroglycerin;isosorbide;glyceryl trinitrate", "nsaid": "nonsteroidal anti-inflammatory;non-steroidal anti-inflammatory;ibuprofen;naproxen;diclofenac;indomethacin;ketorolac;celecoxib;NSAID",
 "opioid": "opioid;opiate;morphine;oxycodone;codeine;fentanyl;hydrocodone;tramadol;methadone", "orlistat": "orlistat", "ppi": "proton pump inhibitor;proton-pump inhibitor;omeprazole;pantoprazole;lansoprazole;esomeprazole;PPI", "statin": "statin",
 # ---- variants: the identifier and the gene symbol the training questions print
 "rs2231142": "rs2231142;ABCG2", "rs328": "rs328;lipoprotein lipase", "rs429358": "rs429358;APOE;apolipoprotein e", "rs4343": "rs4343", "rs662799": "rs662799;APOA5", "rs708272": "rs708272;CETP", "rs738409": "rs738409;PNPLA3", "rs7412": "rs7412;APOE;apolipoprotein e",
 "rs7903146": "rs7903146;TCF7L2", "rs10305492": "rs10305492;GLP1R", "rs11591147": "rs11591147;PCSK9", "rs1205": "rs1205", "rs12740374": "rs12740374;SORT1", "rs1800437": "rs1800437;GIPR", "rs2228145": "rs2228145;IL6R", "rs6511720": "rs6511720;LDLR;LDL receptor",
 "rs10455872": "rs10455872", "rs12916": "rs12916;HMGCR", "rs1333049": "rs1333049;9p21", "rs3798220": "rs3798220", "rs505922": "rs505922", "rs6025": "rs6025;factor v leiden", "rs9939609": "rs9939609;FTO"}
ALIAS["af"] = ALIAS["atrial_fibrillation"]; ALIAS["hf"] = ALIAS["heart_failure"]
def rx(forms):
    ins = [f for f in A(forms) if not (f.isupper() or f in ("eGFR", "apoB", "Lp(a)"))]; cas = [f for f in A(forms) if f not in ins]
    esc = lambda f: f if "(?" in f else re.escape(f)
    p = [re.compile(r"(?<![A-Za-z])(?:" + "|".join(esc(f) for f in L) + ")", fl) for L, fl in ((ins, re.I), (cas, 0)) if L]; return lambda t: any(q.search(t) for q in p)
ENT = {T2[p]["entity"]: (p, T2[p]["split"], T2[p]["kind"]) for p in T2}; assert not [e for e in ENT if e not in ALIAS], [e for e in ENT if e not in ALIAS]
base = lambda t: t[:-8] if t.endswith("_pslope6") else t
TARGETS = {base(c["target"]) for p in G for c in G[p]}; assert not [t for t in TARGETS if t not in ALIAS], [t for t in TARGETS if t not in ALIAS]
PAIRS = {(T2[p]["entity"], base(c["target"])) for p in G for c in G[p]}; M = {e: rx(ALIAS[e]) for e in set(ENT) | TARGETS}
TRAIN = {e for e, (_, s, _) in ENT.items() if s == "train"}
def tag(x):
    t = x["messages"][1]["content"]; hit = {e for e, f in M.items() if f(t)}; pr = {(a, b) for a in hit & set(ENT) for b in hit if (a, b) in PAIRS and a != b}
    return dict(hit=sorted(hit), group="TRAIN" if hit & TRAIN else "OTHER" if hit else "NONE", pair=bool(pr), pair_train=any(a in TRAIN for a, _ in pr), kinds=sorted({ENT[e][2] for e in hit & TRAIN}))
TAG = {x["id"]: tag(x) for x in S}
_C = {}
def load(a):
    if a not in _C: d = json.load(open(H + f"out/{a}.json")); _C[a] = (dict(zip(d["ids"], d["pred"])), dict(zip(d["ids"], d["s0"])))
    return _C[a]
MODELS = (("7B all designs", "base", ["sft_alld"]), ("7B comparisons", "base", ["sft_s0", "sft_s1"]), ("7B twice the questions", "base", ["sft_all"]), ("Qwen2.5-14B", "base14", ["sft14"]), ("Qwen3-14B", "base_q3", ["sft_q3"]))
rng = np.random.default_rng(0); OUT = dict(lexicon=dict(entities=len(ENT), training_entities=len(TRAIN), targets=len(TARGETS), pairs=len(PAIRS)), sets={})
def ci(v, w=None):
    n = len(v); b = [v[rng.integers(0, n, n)].mean() for _ in range(2000)]; return [round(float(v.mean()), 2)] + [round(float(q), 2) for q in np.percentile(b, [2.5, 97.5])]
for s in ("medqa", "medmcqa", "pubmedqa"):
    X = [x for x in S if x["set"] == s]; g = np.array([TAG[x["id"]]["group"] for x in X]); gold = np.array([x["gold"] for x in X]); pr = np.array([TAG[x["id"]]["pair"] for x in X]); pt = np.array([TAG[x["id"]]["pair_train"] for x in X])
    cnt = collections.Counter(e for x in X for e in TAG[x["id"]]["hit"] if e in TRAIN)
    o = dict(n=len(X), share={k: round(100 * float((g == k).mean()), 1) for k in ("TRAIN", "OTHER", "NONE")}, pair=round(100 * float(pr.mean()), 1), pair_train=round(100 * float(pt.mean()), 1),
             train_kinds={k: round(100 * float(np.mean([k in TAG[x["id"]]["kinds"] for x in X])), 1) for k in ("cond", "drug", "gene")}, top_training_entities=cnt.most_common(12), models={})
    for name, b, tr in MODELS:
        Pb, Sb = load(b); cb = np.array([Pb[x["id"]] == x["gold"] for x in X]) * 100.; ct = np.mean([[load(a)[0][x["id"]] == x["gold"] for x in X] for a in tr], 0) * 100.; d = ct - cb; m = {}
        for k, mask in (("all", g != ""), ("TRAIN", g == "TRAIN"), ("OTHER", g == "OTHER"), ("NONE", g == "NONE"), ("PAIRTRAIN", pt), ("PAIR", pr)):
            m[k] = dict(n=int(mask.sum()), before=round(float(cb[mask].mean()), 1), after=round(float(ct[mask].mean()), 1), change=ci(d[mask])) if mask.sum() else None
        i1, i0 = np.where(g == "TRAIN")[0], np.where(g == "NONE")[0]; bb = [d[rng.choice(i1, len(i1))].mean() - d[rng.choice(i0, len(i0))].mean() for _ in range(2000)]
        m["TRAIN minus NONE"] = [round(float(d[i1].mean() - d[i0].mean()), 2)] + [round(float(q), 2) for q in np.percentile(bb, [2.5, 97.5])]
        Pt = load(tr[0])[0]; nopt = X[0]["n_opt"]; m["letters_before"] = [round(100 * float(np.mean([Pb[x["id"]] == k for x in X])), 1) for k in range(nopt)]; m["letters_after"] = [round(100 * float(np.mean([Pt[x["id"]] == k for x in X])), 1) for k in range(nopt)]
        m["by_gold_before"] = [round(float(cb[gold == k].mean()), 1) for k in range(nopt)]; m["by_gold_after"] = [round(float(ct[gold == k].mean()), 1) for k in range(nopt)]
        def centred(a):
            sc = np.array([load(a)[1][x["id"]][:nopt] for x in X]); return float(((sc - sc.mean(0)).argmax(1) == gold).mean() * 100)
        m["letter_centred_before"] = round(centred(b), 1); m["letter_centred_after"] = round(float(np.mean([centred(a) for a in tr])), 1); o["models"][name] = m
    o["gold_letters"] = [round(100 * float((gold == k).mean()), 1) for k in range(X[0]["n_opt"])]; OUT["sets"][s] = o
json.dump(dict(OUT, tags=TAG), open(H + "out/b_bench_overlap.json", "w"))
print(OUT["lexicon"])
for s, o in OUT["sets"].items():
    print(f"\n== {s}: {o['n']} questions | mention TRAIN {o['share']['TRAIN']}% OTHER {o['share']['OTHER']}% NONE {o['share']['NONE']}% | entity+target with an estimated effect {o['pair']}% (training entity {o['pair_train']}%) | training kinds {o['train_kinds']} | gold letters {o['gold_letters']}")
    print("   most mentioned training entities:", o["top_training_entities"])
    for name, m in o["models"].items():
        print(f"   {name}: " + " | ".join(f"{k} n={v['n']} {v['before']}->{v['after']} {v['change'][0]:+.1f} [{v['change'][1]:+.1f}, {v['change'][2]:+.1f}]" for k, v in m.items() if isinstance(v, dict)) + f" | TRAIN-NONE {m['TRAIN minus NONE']}")
        print(f"      letters chosen before {m['letters_before']} after {m['letters_after']} | right by gold letter before {m['by_gold_before']} after {m['by_gold_after']} | letter-centred {m['letter_centred_before']} -> {m['letter_centred_after']}")
