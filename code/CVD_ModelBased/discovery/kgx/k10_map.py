#!/usr/bin/env python3
"""KG bridge, step 1 — map every entity and target of the judgement tasks to nodes of the merged biomedical knowledge graph (/path/to/knowledge_graph: OptimusKG backbone + Open Targets + Monarch + Reactome ...).
Conditions -> one Disease node (by the search names below: exact name first, otherwise the nearest name by SapBERT among well-connected disease nodes); biomarkers -> measurement-trait nodes; variants -> gene nodes; drug classes -> member Drug nodes.
No cohort data are read.   Usage: python kgx/k10_map.py  ->  out/kgx/map.json (+ a table to review on screen)"""
import os, sys, json, glob
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); KG = "/path/to/knowledge_graph/"; OUT = ROOT + "/out/kgx/"; N = json.load(open(ROOT + "/out/rl/kg_names.json"))
COND = {"af": "atrial fibrillation", "alcohol_disorder": "alcohol use disorder", "anaemia": "anemia", "angina": "angina pectoris", "any_cancer": "cancer", "aortic_stenosis": "aortic valve stenosis", "back_pain": "low back pain", "bladder_cancer": "urinary bladder cancer", "blood_cancer": "hematologic cancer",
        "carpal_tunnel": "carpal tunnel syndrome", "cirrhosis": "cirrhosis of liver", "coeliac_disease": "celiac disease", "conduction_disorder": "cardiac conduction defect", "copd": "chronic obstructive pulmonary disease", "death": None, "mace": None, "depression": "major depressive disorder", "diabetic_eye_disease": "diabetic retinopathy",
        "diverticular_disease": "diverticular disease", "electrolyte_disorder": "hyponatremia", "falls_syncope": "syncope", "fatty_liver": "non-alcoholic fatty liver disease", "gallstones": "cholelithiasis", "gi_bleeding": "gastrointestinal hemorrhage", "haemochromatosis": "hemochromatosis", "haemorrhagic_stroke": "intracerebral hemorrhage",
        "hearing_loss": "hearing loss", "heart_block_pacemaker": "atrioventricular block", "hf": "heart failure", "hip_fracture": "hip fracture", "irritable_bowel": "irritable bowel syndrome", "ischaemic_heart_disease": "coronary artery disease", "ischaemic_stroke": "ischemic stroke", "kidney_stones": "nephrolithiasis", "lipid_disorder": "hypercholesterolemia",
        "lupus": "systemic lupus erythematosus", "macular_degeneration": "age-related macular degeneration", "mitral_valve_disease": "mitral valve disease", "mood_disorders": "mood disorder", "motor_neuron_disease": "amyotrophic lateral sclerosis", "obstructive_uropathy": "obstructive uropathy", "oesophageal_cancer": "esophageal cancer",
        "parkinsons_disease": "Parkinson disease", "peptic_ulcer": "peptic ulcer disease", "peripheral_artery_disease": "peripheral arterial disease", "peripheral_neuropathy_diabetic": "diabetic neuropathy", "polymyalgia_giant_cell_arteritis": "giant cell arteritis", "pressure_ulcer": "decubitus ulcer", "prostatic_hyperplasia": "benign prostatic hyperplasia",
        "psychotic_disorders": "psychotic disorder", "pulmonary_fibrosis": "idiopathic pulmonary fibrosis", "reflux_disease": "gastroesophageal reflux disease", "restless_legs_or_other_movement": "restless legs syndrome", "retinal_vascular_occlusion": "retinal vein occlusion", "self_harm": "suicidal behavior", "skin_cancer_nonmelanoma": "non-melanoma skin carcinoma",
        "sleep_apnoea": "obstructive sleep apnea", "stomach_cancer": "gastric cancer", "stress_related_disorder": "post-traumatic stress disorder", "subarachnoid_haemorrhage": "subarachnoid hemorrhage", "substance_use_disorder": "substance use disorder", "tia": "transient ischemic attack", "tobacco_use_disorder": "nicotine dependence", "type1_diabetes": "type 1 diabetes mellitus",
        "type2_diabetes": "type 2 diabetes mellitus", "venous_thromboembolism": "venous thromboembolism", "vitamin_d_deficiency": "vitamin D deficiency", "liver_cancer": "hepatocellular carcinoma", "lung_cancer": "lung cancer", "kidney_cancer": "kidney cancer", "pancreatic_cancer": "pancreatic carcinoma", "thyroid_cancer": "thyroid cancer", "ovarian_cancer": "ovarian cancer",
        "prostate_cancer": "prostate cancer", "breast_cancer": "breast cancer", "colorectal_cancer": "colorectal cancer", "melanoma": "melanoma", "dementia": "dementia", "pneumonia": "pneumonia", "sepsis": "sepsis", "cellulitis": "cellulitis", "urinary_tract_infection": "urinary tract infection", "urinary_incontinence": "urinary incontinence", "varicose_veins": "varicose veins",
        "erectile_dysfunction": "erectile dysfunction", "eating_disorder": "eating disorder", "personality_disorder": "personality disorder", "inguinal_hernia": "inguinal hernia", "hypotension": "hypotension", "delirium": "delirium", "infective_endocarditis": "infective endocarditis", "thrombocytopenia": "thrombocytopenia", "polyneuropathy": "polyneuropathy"}
BIO = {"ldl": "EFO_0004611", "hdl": "EFO_0004612", "tg": "EFO_0004530", "apob": "EFO_0004615", "crp": "EFO_0004458", "hba1c": "EFO_0004541", "bmi": "EFO_0004340", "sbp": "EFO_0006335", "egfr": "OBA_0003747", "lpa": "lipoprotein A measurement", "glucose": "glucose measurement", "weight": "body weight"}
VAR = {"9p21 locus": ["CDKN2B-AS1", "CDKN2B", "CDKN2A"], "SORT1/CELSR2 1p13": ["SORT1", "CELSR2", "PSRC1"]}
DRUG = {"ace_inhibitor": ["ramipril", "lisinopril", "perindopril", "enalapril"], "allopurinol": ["allopurinol"], "alpha_blocker": ["doxazosin", "tamsulosin", "alfuzosin"], "aminosalicylate": ["mesalamine", "sulfasalazine"], "amiodarone": ["amiodarone"], "antiepileptic": ["valproic acid", "carbamazepine", "lamotrigine", "levetiracetam", "phenytoin"],
        "antihistamine": ["cetirizine", "loratadine", "fexofenadine", "chlorpheniramine"], "antipsychotic": ["olanzapine", "quetiapine", "risperidone", "haloperidol", "aripiprazole"], "arb": ["losartan", "candesartan", "irbesartan", "valsartan"], "aspirin": ["aspirin"], "benzodiazepine_z": ["diazepam", "temazepam", "zopiclone", "zolpidem", "lorazepam"],
        "beta_blocker": ["atenolol", "bisoprolol", "propranolol", "metoprolol"], "bisphosphonate": ["alendronic acid", "risedronic acid", "zoledronic acid"], "breast_cancer_endocrine": ["tamoxifen", "anastrozole", "letrozole", "exemestane"], "calcium_channel_blocker": ["amlodipine", "felodipine", "nifedipine", "diltiazem", "verapamil"], "clopidogrel": ["clopidogrel"],
        "colchicine": ["colchicine"], "digoxin": ["digoxin"], "dopaminergic": ["levodopa", "ropinirole", "pramipexole"], "dpp4_inhibitor": ["sitagliptin", "linagliptin", "saxagliptin", "vildagliptin"], "ezetimibe": ["ezetimibe"], "fibrate": ["fenofibrate", "bezafibrate", "gemfibrozil"], "finasteride": ["finasteride", "dutasteride"], "gabapentinoid": ["gabapentin", "pregabalin"],
        "glitazone": ["pioglitazone", "rosiglitazone"], "hrt": ["estradiol", "conjugated estrogens", "norethisterone"], "inhaled_steroid": ["beclomethasone dipropionate", "budesonide", "fluticasone propionate"], "iron": ["ferrous sulfate", "ferrous fumarate"], "levothyroxine": ["levothyroxine"], "loop_diuretic": ["furosemide", "bumetanide"], "metformin": ["metformin"],
        "methotrexate": ["methotrexate"], "mirtazapine_snri": ["mirtazapine", "venlafaxine", "duloxetine"], "nicotine_replacement": ["nicotine"], "nitrate": ["isosorbide mononitrate", "nitroglycerin", "isosorbide dinitrate"], "nsaid": ["ibuprofen", "naproxen", "diclofenac"], "opioid": ["codeine", "tramadol", "morphine", "oxycodone"], "oral_steroid": ["prednisolone", "prednisone", "dexamethasone"],
        "orlistat": ["orlistat"], "ppi": ["omeprazole", "lansoprazole", "esomeprazole", "pantoprazole"], "spironolactone": ["spironolactone", "eplerenone"], "ssri": ["sertraline", "citalopram", "fluoxetine", "paroxetine", "escitalopram"], "statin": ["simvastatin", "atorvastatin", "rosuvastatin", "pravastatin"], "sulfonylurea": ["gliclazide", "glimepiride", "glipizide"],
        "thiazide": ["bendroflumethiazide", "indapamide", "hydrochlorothiazide"], "tiotropium": ["tiotropium"], "tricyclic": ["amitriptyline", "nortriptyline", "dosulepin"], "triptan": ["sumatriptan", "rizatriptan", "zolmitriptan"], "warfarin": ["warfarin"]}
n = pq.read_table(KG + "nodes.parquet", columns=["id", "type", "name", "degree"]).to_pandas(); n["lname"] = n.name.fillna("").str.lower().str.strip()
dis = n[n.type == "Disease"]; byname = {k: g.sort_values("degree", ascending=False) for k, g in dis.groupby("lname")}; big = dis[dis.degree >= 200].reset_index(drop=True)
d = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--cambridgeltl--SapBERT-from-PubMedBERT-fulltext/snapshots/*"))[0]
from transformers import AutoTokenizer, AutoModel
tok = AutoTokenizer.from_pretrained(d); m = AutoModel.from_pretrained(d).eval().to("cuda:0" if torch.cuda.is_available() else "cpu")
def emb(xs):
    out = []
    for i in range(0, len(xs), 256):
        with torch.no_grad(): out.append(m(**tok(xs[i:i + 256], return_tensors="pt", padding=True, truncation=True, max_length=32).to(m.device)).last_hidden_state[:, 0].float().cpu().numpy())
    v = np.concatenate(out); return v / np.linalg.norm(v, axis=1, keepdims=True)
EB = emb(list(big.lname)); M = {"cond": {}, "bio": {}, "var": {}, "drug": {}}; rows = []
for c in N["conds"]:
    q = COND.get(c, c.replace("_", " "))
    if q is None: M["cond"][c] = None; rows.append((c, "-", "(not a disease: left unmapped)", "", 0, "")); continue
    if q.lower() in byname: r = byname[q.lower()].iloc[0]; how = "exact"
    else: s = EB @ emb([q.lower()])[0]; j = int(np.argmax(s)); r = big.iloc[j]; how = f"nearest {s[j]:.2f}"
    M["cond"][c] = dict(id=r["id"], name=r["name"], how=how); rows.append((c, q, r["name"], r["id"], int(r["degree"]), how))
for b, v in BIO.items():
    if v in set(dis.id): r = dis[dis.id == v].iloc[0]; how = "id"
    elif v.lower() in byname: r = byname[v.lower()].iloc[0]; how = "exact"
    else: s = EB @ emb([v.lower()])[0]; j = int(np.argmax(s)); r = big.iloc[j]; how = f"nearest {s[j]:.2f}"
    M["bio"][b] = dict(id=r["id"], name=r["name"], how=how); rows.append((b, v, r["name"], r["id"], int(r["degree"]), how))
for b in N["bio"]:
    if b.endswith("_pslope6"): M["bio"][b] = M["bio"][b[:-8]]
genes = n[n.type == "Gene"]; gsym = {k: g.sort_values("degree", ascending=False).iloc[0] for k, g in genes.groupby("name")}
for rs, g in N["var"].items():
    ids = [dict(id=gsym[s]["id"], name=s) for s in VAR.get(g, [g]) if s in gsym]; M["var"][rs] = ids; rows.append((rs, g, ",".join(x["name"] for x in ids), ",".join(x["id"] for x in ids), int(sum(gsym[x["name"]]["degree"] for x in ids)), "symbol"))
drugs = n[n.type == "Drug"]; dname = {k: g.sort_values("degree", ascending=False).iloc[0] for k, g in drugs.groupby("lname")}
for c in N["drug"]:
    ids = [dict(id=dname[x]["id"], name=x) for x in DRUG[c] if x in dname]; M["drug"][c] = ids; miss = [x for x in DRUG[c] if x not in dname]; rows.append((c, "|".join(DRUG[c]), ",".join(x["name"] for x in ids), "", int(sum(dname[x["name"]]["degree"] for x in ids)), "name" + (f" MISSING {miss}" if miss else "")))
json.dump(M, open(OUT + "map.json", "w"), indent=0)
for r in rows: print(f"{r[0][:30]:30s} | {str(r[1])[:34]:34s} -> {str(r[2])[:44]:44s} {str(r[3])[:16]:16s} deg {r[4]:6d} {r[5]}")
