#!/usr/bin/env python3
"""Toolbox data layer v2: (1) dx.parquet — first hospital-record date of ~90 conditions per person, in years from the assessment visit (negative = before baseline, NaN = never);
(2) rxidx.parquet — first / last primary-care prescription day of 46 drug classes (people with >=1 year of earlier prescribing history only). Person level, mode 600."""
import pandas as pd, numpy as np, glob, os, re, pyarrow.parquet as pq
E = "/path/to/cohort_tables/"; D = E + "ukb_cvd/"; T = D + "tb/"
DX = {"hypertension": r"^(I10|I11|I12|I13|I15)", "ischaemic_heart_disease": r"^(I20|I21|I22|I23|I24|I25)", "myocardial_infarction": r"^(I21|I22|I23)", "angina": r"^I20", "heart_failure": r"^(I50|I110|I130|I132)", "atrial_fibrillation": r"^I48",
 "ischaemic_stroke": r"^(I63|I64)", "tia": r"^G45", "haemorrhagic_stroke": r"^(I60|I61|I62)", "peripheral_artery_disease": r"^(I702|I739|I743|I744)", "aortic_stenosis": r"^(I350|I352)", "mitral_valve_disease": r"^I34", "cardiomyopathy": r"^I42",
 "venous_thromboembolism": r"^(I26|I80|I81|I82)", "pulmonary_embolism": r"^I26", "aortic_aneurysm": r"^I71", "varicose_veins": r"^I83", "hypotension": r"^I95", "conduction_disorder": r"^(I44|I45)", "pulmonary_hypertension": r"^I27",
 "type2_diabetes": r"^E11", "type1_diabetes": r"^E10", "obesity": r"^E66", "lipid_disorder": r"^E78", "hypothyroidism": r"^E03", "hyperthyroidism": r"^E05", "gout": r"^M10", "vitamin_d_deficiency": r"^E55", "electrolyte_disorder": r"^E87",
 "chronic_kidney_disease": r"^N18", "acute_kidney_injury": r"^N17", "kidney_stones": r"^N20", "urinary_tract_infection": r"^N390", "prostatic_hyperplasia": r"^N40", "urinary_incontinence": r"^(N393|N394|R32)",
 "reflux_disease": r"^K21", "peptic_ulcer": r"^(K25|K26|K27)", "gallstones": r"^K80", "pancreatitis": r"^(K85|K86)", "fatty_liver": r"^(K760|K758)", "cirrhosis": r"^(K74|K703)", "diverticular_disease": r"^K57", "inflammatory_bowel_disease": r"^(K50|K51)",
 "irritable_bowel": r"^K58", "inguinal_hernia": r"^K40", "gi_bleeding": r"^(K920|K921|K922)", "copd": r"^J44", "asthma": r"^J45", "pneumonia": r"^(J12|J13|J14|J15|J16|J17|J18)", "sleep_apnoea": r"^G473", "pulmonary_fibrosis": r"^J84",
 "dementia": r"^(F00|F01|F02|F03|G30)", "parkinsons_disease": r"^G20", "epilepsy": r"^G40", "migraine": r"^G43", "depression": r"^(F32|F33)", "anxiety": r"^F41", "alcohol_disorder": r"^(F10|K70)", "delirium": r"^F05", "polyneuropathy": r"^(G62|G63)",
 "carpal_tunnel": r"^G560", "osteoarthritis": r"^(M15|M16|M17|M18|M19)", "rheumatoid_arthritis": r"^(M05|M06)", "osteoporosis": r"^(M80|M81)", "back_pain": r"^M54", "hip_fracture": r"^S72", "cataract": r"^(H25|H26)", "glaucoma": r"^H40",
 "diabetic_eye_disease": r"^(H360|E113|E103)", "macular_degeneration": r"^H353", "hearing_loss": r"^(H90|H91)", "psoriasis": r"^L40", "cellulitis": r"^L03", "anaemia": r"^(D50|D51|D52|D53|D64)", "sepsis": r"^(A40|A41)",
 "any_cancer": r"^C(?!44)", "colorectal_cancer": r"^(C18|C19|C20)", "lung_cancer": r"^C34", "breast_cancer": r"^C50", "prostate_cancer": r"^C61", "bladder_cancer": r"^C67", "kidney_cancer": r"^C64", "pancreatic_cancer": r"^C25", "liver_cancer": r"^C22",
 "skin_cancer_nonmelanoma": r"^C44", "blood_cancer": r"^(C81|C82|C83|C84|C85|C88|C90|C91|C92|C93|C94|C95|C96)", "erectile_dysfunction": r"^N484", "insomnia": r"^(G470|F510)", "falls_syncope": r"^(R55|R296)", "pressure_ulcer": r"^L89", "thrombocytopenia": r"^D69"}
cols = None; parts = []
for p in sorted(glob.glob(D + "part*.parquet")):
    if cols is None: cols = ["eid", "53-0.0"] + [c for c in pq.read_schema(p).names if c.startswith(("41270-", "41280-"))]
    parts.append(pd.read_parquet(p, columns=cols))
df = pd.concat(parts, ignore_index=True).replace("", np.nan); df["eid"] = df.eid.astype(int); t0 = pd.to_datetime(df["53-0.0"], errors="coerce"); out = []
for c in [c for c in df.columns if c.startswith("41270-")]:
    s = df[c]; m = s.notna(); out.append(pd.DataFrame({"eid": df.eid[m].values, "code": s[m].values, "date": pd.to_datetime(df[c.replace("41270", "41280")][m], errors="coerce").values}))
icd = pd.concat(out, ignore_index=True).merge(pd.DataFrame({"eid": df.eid, "b": t0}), on="eid"); icd["yr"] = (icd.date - icd.b).dt.days / 365.25; eids = df.eid.values; del df, parts
M = pd.DataFrame({"eid": eids})
for k, pat in DX.items():
    f = icd[icd.code.str.match(pat)].groupby("eid").yr.min(); M["t_" + k] = M.eid.map(f).astype("float32"); print(k, int(M["t_" + k].notna().sum()), int((M["t_" + k] <= 0).sum()), flush=True)
M.to_parquet(T + "dx.parquet", index=False); os.chmod(T + "dx.parquet", 0o600)
rx = pd.read_parquet(E + "rx.parquet").merge(pd.read_parquet(E + "ingredients.parquet")[["ingredient_id", "name"]], on="ingredient_id"); rx["name"] = rx.name.str.lower(); span = pd.read_parquet(E + "rx_span.parquet")
CL = {"statin": ["simvastatin", "atorvastatin", "rosuvastatin", "pravastatin", "fluvastatin"], "metformin": ["metformin"], "sulfonylurea": ["gliclazide", "glimepiride", "glipizide", "glibenclamide", "tolbutamide"],
 "insulin": ["insulin glargine", "insulin aspart", "insulin detemir", "insulin lispro", "isophane insulin", "insulin", "insulin human"], "dpp4_inhibitor": ["sitagliptin", "linagliptin", "vildagliptin", "saxagliptin", "alogliptin"], "glitazone": ["pioglitazone", "rosiglitazone"],
 "glucose": ["metformin", "gliclazide", "glimepiride", "glipizide", "glibenclamide", "tolbutamide", "sitagliptin", "linagliptin", "vildagliptin", "saxagliptin", "alogliptin", "pioglitazone", "rosiglitazone"],
 "ace_inhibitor": ["ramipril", "lisinopril", "perindopril", "enalapril", "captopril"], "arb": ["losartan", "candesartan", "irbesartan", "valsartan", "telmisartan", "olmesartan"], "raas": ["ramipril", "lisinopril", "perindopril", "enalapril", "captopril", "losartan", "candesartan", "irbesartan", "valsartan", "telmisartan", "olmesartan"],
 "calcium_channel_blocker": ["amlodipine", "felodipine", "nifedipine", "lercanidipine", "diltiazem", "verapamil"], "thiazide": ["bendroflumethiazide", "indapamide", "chlortalidone"], "loop_diuretic": ["furosemide", "bumetanide"],
 "bp": ["ramipril", "lisinopril", "perindopril", "enalapril", "losartan", "candesartan", "irbesartan", "valsartan", "amlodipine", "felodipine", "nifedipine", "lercanidipine", "bendroflumethiazide", "indapamide"],
 "beta_blocker": ["atenolol", "bisoprolol", "metoprolol", "propranolol", "carvedilol", "nebivolol", "sotalol"], "aspirin": ["aspirin"], "clopidogrel": ["clopidogrel"], "warfarin": ["warfarin"], "ppi": ["omeprazole", "lansoprazole", "esomeprazole", "pantoprazole", "rabeprazole"],
 "nsaid": ["ibuprofen", "diclofenac", "naproxen", "meloxicam", "celecoxib", "etoricoxib"], "ssri": ["citalopram", "sertraline", "fluoxetine", "paroxetine", "escitalopram"], "tricyclic": ["amitriptyline", "nortriptyline", "dosulepin"],
 "mirtazapine_snri": ["venlafaxine", "mirtazapine", "duloxetine"], "antipsychotic": ["olanzapine", "quetiapine", "risperidone", "aripiprazole", "haloperidol"], "oral_steroid": ["prednisolone"], "inhaled_steroid": ["beclometasone", "budesonide"],
 "levothyroxine": ["levothyroxine"], "allopurinol": ["allopurinol"], "bisphosphonate": ["alendronic acid", "ibandronic acid"], "hrt": ["estradiol", "tibolone"], "gabapentinoid": ["gabapentin", "pregabalin"], "opioid": ["codeine", "tramadol", "morphine", "dihydrocodeine", "oxycodone"],
 "antiepileptic": ["valproic acid", "sodium valproate", "carbamazepine", "lamotrigine", "levetiracetam"], "methotrexate": ["methotrexate"], "ezetimibe": ["ezetimibe"], "fibrate": ["fenofibrate", "bezafibrate"], "nitrate": ["isosorbide mononitrate", "glyceryl trinitrate"],
 "digoxin": ["digoxin"], "spironolactone": ["spironolactone", "eplerenone"], "alpha_blocker": ["doxazosin", "tamsulosin", "alfuzosin"], "orlistat": ["orlistat"], "benzodiazepine_z": ["diazepam", "zopiclone", "temazepam", "lorazepam"], "antihistamine": ["cetirizine", "loratadine", "fexofenadine"],
 "colchicine": ["colchicine"], "tiotropium": ["tiotropium"], "testosterone": ["testosterone"], "breast_cancer_endocrine": ["tamoxifen", "anastrozole", "letrozole"], "finasteride": ["finasteride", "dutasteride"], "hydroxychloroquine": ["hydroxychloroquine"], "amiodarone": ["amiodarone"]}
out = []
for c, names in CL.items():
    g = rx[rx.name.isin(names)].groupby("eid").agg(idx=("first_day", "min"), last=("last_day", "max"), scripts=("n_scripts", "sum")).reset_index().merge(span, on="eid"); g = g[g.idx - g.first_rx_day >= 365]; g["cls"] = c; out.append(g[["eid", "cls", "idx", "last", "scripts", "last_rx_day"]]); print(c, len(g), flush=True)
pd.concat(out).to_parquet(T + "rxidx.parquet", index=False); os.chmod(T + "rxidx.parquet", 0o600)
span.to_parquet(T + "rxspan.parquet", index=False); os.chmod(T + "rxspan.parquet", 0o600)
