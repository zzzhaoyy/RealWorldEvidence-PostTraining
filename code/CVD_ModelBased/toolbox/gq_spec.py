"""RWE-Q v2 (generalisable questions) — the fixed list of scans, shared by the scan step (run once per regional fold) and the build step. No data access here."""
nice = lambda s: s.replace("_", " ")
# ---- populations: text used in the question -> where-expression
POP = {
 "type 2 diabetes": "dm==1", "hypertension (a hospital diagnosis or blood-pressure-lowering treatment)": "c_htn==1 | bpmed==1", "coronary heart disease": "chd==1", "atrial fibrillation": "af==1", "heart failure": "hf==1",
 "chronic kidney disease (eGFR 15-59 or albuminuria)": "ckd==1", "obesity (BMI of 30 or more)": "bmi>=30", "COPD": "c_copd==1", "asthma": "c_asthma==1", "depression": "c_depression==1", "osteoarthritis": "c_osteoarthritis==1",
 "a previous cancer": "cancer==1", "gout": "c_gout==1", "hypothyroidism": "c_hypothyroid==1", "gastro-oesophageal reflux disease": "c_gord==1", "anaemia": "c_anaemia==1", "rheumatoid arthritis": "c_ra==1", "psoriasis": "c_psoriasis==1",
 "migraine": "c_migraine==1", "an anxiety disorder": "c_anxiety==1", "a previous ischaemic stroke": "stroke==1", "a previous myocardial infarction": "mi==1", "peripheral artery disease": "pad==1", "sleep apnoea": "c_osa==1",
 "previous venous thromboembolism": "c_vte==1", "none of cardiovascular disease, diabetes, cancer or heart failure": "ascvd==0 & dm==0 & cancer==0 & hf==0",
 "type 2 diabetes together with atherosclerotic cardiovascular disease": "dm==1 & ascvd==1", "type 2 diabetes together with obesity (BMI of 30 or more)": "dm==1 & bmi>=30",
 "both hypertension (a hospital diagnosis or blood-pressure-lowering treatment) and type 2 diabetes": "(c_htn==1 | bpmed==1) & dm==1", "current smoking": "cur==1", "cholesterol-lowering treatment": "statin==1",
 "atherosclerotic cardiovascular disease": "ascvd==1", "osteoporosis": "c_osteoporosis==1", "an alcohol-related diagnosis": "c_alcohol==1", "valvular heart disease": "c_valve==1",
 "female sex and age 60 or older": "male==0 & age>=60", "male sex and age 60 or older": "male==1 & age>=60", "age below 50": "age<50"}
# ---- baseline markers: key -> (high, low, text high, text low, conditions excluded from the candidate list because they define the marker, restriction added to the population)
MARK = {
 "ldl": ("ldl>=4.1", "ldl<3.0", "LDL-C of 4.1 mmol/L or more", "LDL-C below 3.0 mmol/L", ["lipid_disorder"], None),
 "tg": ("tg>=2.3", "tg<1.2", "triglycerides of 2.3 mmol/L or more", "triglycerides below 1.2 mmol/L", ["lipid_disorder"], None),
 "hdl": ("hdl<1.0", "hdl>=1.5", "HDL-C below 1.0 mmol/L", "HDL-C of 1.5 mmol/L or more", ["lipid_disorder"], None),
 "apob": ("apob>=1.2", "apob<0.9", "apolipoprotein B of 1.2 g/L or more", "apolipoprotein B below 0.9 g/L", ["lipid_disorder"], None),
 "lpa": ("lpa>=125", "lpa<30", "lipoprotein(a) of 125 nmol/L or more", "lipoprotein(a) below 30 nmol/L", [], None),
 "athero": ("tg>=2.3 & hdl<1.0", "tg<1.7 & hdl>=1.2", "both triglycerides of 2.3 mmol/L or more and HDL-C below 1.0 mmol/L", "both triglycerides below 1.7 mmol/L and HDL-C of 1.2 mmol/L or more", ["lipid_disorder"], None),
 "hba1c": ("hba1c>=42 & hba1c<48", "hba1c<36", "HbA1c of 42-47 mmol/mol", "HbA1c below 36 mmol/mol", ["type2_diabetes", "type1_diabetes", "diabetic_eye_disease"], "dm==0"),
 "hba1c_dm": ("hba1c>=64", "hba1c<53", "HbA1c of 64 mmol/mol or more", "HbA1c below 53 mmol/mol", ["type2_diabetes", "type1_diabetes", "diabetic_eye_disease"], "dm==1"),
 "glyc_tg": ("hba1c>=42 & tg>=2.3", "hba1c<39 & tg<1.7", "both HbA1c of 42 mmol/mol or more and triglycerides of 2.3 mmol/L or more", "both HbA1c below 39 mmol/mol and triglycerides below 1.7 mmol/L",
             ["type2_diabetes", "type1_diabetes", "diabetic_eye_disease", "lipid_disorder"], "dm==0"),
 "crp": ("crp>=3", "crp<1", "hs-CRP of 3 mg/L or more", "hs-CRP below 1 mg/L", [], None),
 "bmi": ("bmi>=35", "bmi<25", "BMI of 35 or more", "BMI below 25", ["obesity"], None),
 "sbp": ("sbp>=160", "sbp<125", "systolic blood pressure of 160 mmHg or more", "systolic blood pressure below 125 mmHg", ["hypertension", "hypotension"], None),
 "egfr": ("egfr<60", "egfr>=90", "eGFR below 60", "eGFR of 90 or more", ["chronic_kidney_disease", "acute_kidney_injury"], None)}
def r1_specs():
    out = []
    for pn, pw in POP.items():
        for mk, (hi, lo, dhi, dlo, excl, restr) in MARK.items():
            if mk in ("hba1c", "glyc_tg") and "dm==1" in pw: continue
            if mk == "hba1c_dm" and pw != "dm==1" and "dm==1" not in pw: continue
            if mk == "hba1c_dm" and "dm==0" in pw: continue
            if mk == "bmi" and "bmi" in pw: continue
            if mk == "egfr" and "ckd" in pw: continue
            if mk == "sbp" and "c_htn" in pw: continue
            w = pw if (restr is None or restr in pw) else f"({pw}) & {restr}"; out.append(dict(key=f"{pn}||{mk}", pop=pn, mark=mk, where=w, high=hi, low=lo, excl=excl))
    for mk, (hi, lo, dhi, dlo, excl, restr) in MARK.items(): out.append(dict(key=f"REF||{mk}", pop="REF", mark=mk, where=restr or "all", high=hi, low=lo, excl=excl))
    return out
# ---- trajectory features over the six years after baseline (primary-care values): key -> (column, high expr, low expr, text high, text low, description, excluded conditions)
TRJ = {
 "sbp_var": ("sbp_sd6", "sbp_sd6>=13", "sbp_sd6<9.5", "13 mmHg or more", "below 9.5 mmHg", "the visit-to-visit standard deviation of systolic blood pressure (at least four readings)", ["hypertension", "hypotension"]),
 "hba1c_var": ("hba1c_sd6", "hba1c_sd6>=7", "hba1c_sd6<3", "7 mmol/mol or more", "below 3 mmol/mol", "the within-person standard deviation of HbA1c (at least four measurements)", ["type2_diabetes", "type1_diabetes", "diabetic_eye_disease"]),
 "ldl_var": ("ldl_sd6", "ldl_sd6>=0.6", "ldl_sd6<0.3", "0.6 mmol/L or more", "below 0.3 mmol/L", "the within-person standard deviation of LDL-C (at least four measurements)", ["lipid_disorder"]),
 "wt_var": ("weight_sd6", "weight_sd6>=3.5", "weight_sd6<1.8", "3.5 kg or more", "below 1.8 kg", "the within-person standard deviation of body weight (at least four measurements)", ["obesity"]),
 "wt_loss": ("weight_slope6", "weight_slope6<=-1", "weight_slope6>-0.3 & weight_slope6<0.3", "a loss of 1 kg per year or more", "a change of less than 0.3 kg per year in either direction", "the slope of body weight (at least three measurements over two or more years)", ["obesity"]),
 "wt_gain": ("weight_slope6", "weight_slope6>=1", "weight_slope6>-0.3 & weight_slope6<0.3", "a gain of 1 kg per year or more", "a change of less than 0.3 kg per year in either direction", "the slope of body weight (at least three measurements over two or more years)", ["obesity"]),
 "egfr_decl": ("egfr_slope6", "egfr_slope6<=-1.5", "egfr_slope6>=0.5", "a decline of 1.5 mL/min/1.73m2 per year or more", "a rise of 0.5 mL/min/1.73m2 per year or more", "the slope of eGFR (at least three measurements over two or more years)", ["chronic_kidney_disease", "acute_kidney_injury"]),
 "hba1c_rise": ("hba1c_slope6", "hba1c_slope6>=1", "hba1c_slope6<=0", "a rise of 1 mmol/mol per year or more", "no rise", "the slope of HbA1c (at least three measurements over two or more years)", ["type2_diabetes", "type1_diabetes", "diabetic_eye_disease"]),
 "ldl_level": ("ldl_mean6", "ldl_mean6>=3.5", "ldl_mean6<2.7", "3.5 mmol/L or more", "below 2.7 mmol/L", "the mean LDL-C", ["lipid_disorder"]),
 "tg_level": ("tg_mean6", "tg_mean6>=1.7", "tg_mean6<1.0", "1.7 mmol/L or more", "below 1.0 mmol/L", "the mean triglyceride level", ["lipid_disorder"]),
 "hdl_level": ("hdl_mean6", "hdl_mean6<1.2", "hdl_mean6>=1.7", "below 1.2 mmol/L", "1.7 mmol/L or more", "the mean HDL-C", ["lipid_disorder"]),
 "sbp_level": ("sbp_mean6", "sbp_mean6>=140", "sbp_mean6<125", "140 mmHg or more", "below 125 mmHg", "the mean systolic blood pressure", ["hypertension", "hypotension"])}
TPOP = {"REF": "all", "type 2 diabetes": "dm==1", "hypertension (a hospital diagnosis or blood-pressure-lowering treatment)": "c_htn==1 | bpmed==1", "atherosclerotic cardiovascular disease": "ascvd==1", "obesity (BMI of 30 or more)": "bmi>=30",
        "age 65 or older": "age>=65", "chronic kidney disease (eGFR 15-59 or albuminuria)": "ckd==1", "a previous cancer": "cancer==1", "cholesterol-lowering treatment": "statin==1", "female sex": "male==0", "male sex": "male==1"}
def r5_specs(): return [dict(key=f"{pn}||{tk}", pop=pn, trj=tk, where=pw, high=v[1], low=v[2], excl=v[6]) for pn, pw in TPOP.items() for tk, v in TRJ.items()]
# ---- biomarkers and drug classes
FN = {"weight": ("body weight", "kg"), "sbp": ("systolic blood pressure", "mmHg"), "hba1c": ("HbA1c", "mmol/mol"), "ldl": ("LDL-C", "mmol/L"), "hdl": ("HDL-C", "mmol/L"), "tg": ("triglycerides", "mmol/L"), "egfr": ("eGFR", "mL/min/1.73m2"), "glucose": ("glucose", "mmol/L")}
PF = ["hba1c", "ldl", "hdl", "tg", "egfr", "sbp", "weight"]; BIO = ["weight", "sbp", "hba1c", "ldl", "hdl", "tg", "egfr", "glucose"]
AGG = ("glucose", "bp", "raas")
INDICATED = {"hba1c": ["metformin", "sulfonylurea", "insulin", "dpp4_inhibitor", "glitazone"], "glucose": ["metformin", "sulfonylurea", "insulin", "dpp4_inhibitor", "glitazone"], "ldl": ["statin", "ezetimibe", "fibrate"], "hdl": ["statin", "ezetimibe", "fibrate"],
             "tg": ["statin", "ezetimibe", "fibrate"], "sbp": ["ace_inhibitor", "arb", "calcium_channel_blocker", "thiazide", "beta_blocker", "loop_diuretic", "alpha_blocker", "spironolactone"], "weight": ["orlistat"], "egfr": []}
DPOP = {"": "all", " with type 2 diabetes": "dm==1", " aged 65 or older": "age>=65"}
TARGET = [("statin", "ldl", 2.0, "LDL-C below 2.0 mmol/L", "a statin"), ("statin", "ldl", 1.8, "LDL-C below 1.8 mmol/L", "a statin"), ("metformin", "hba1c", 53, "HbA1c below 53 mmol/mol", "metformin"),
          ("glucose", "hba1c", 48, "HbA1c below 48 mmol/mol", "an oral glucose-lowering drug"), ("bp", "sbp", 140, "systolic blood pressure below 140 mmHg", "a blood-pressure-lowering drug (ACE inhibitor, ARB, calcium-channel blocker or thiazide)"),
          ("bp", "sbp", 130, "systolic blood pressure below 130 mmHg", "a blood-pressure-lowering drug (ACE inhibitor, ARB, calcium-channel blocker or thiazide)")]
SUB = {"type 2 diabetes": "dm==1", "atherosclerotic cardiovascular disease": "ascvd==1", "age 65 or older": "age>=65", "female sex": "male==0", "current smoking": "cur==1", "BMI of 30 or more": "bmi>=30", "hs-CRP of 3 mg/L or more": "crp>=3",
       "lipoprotein(a) of 125 nmol/L or more": "lpa>=125", "eGFR below 60": "egfr<60", "depression on record": "c_depression==1", "ten or more prescribed drugs": "n_drugs>=10", "a coronary polygenic score in the top third": "prs_top==1",
       "atrial fibrillation": "af==1", "heart failure": "hf==1"}
PAIRS = [("type2_diabetes", "chronic_kidney_disease"), ("atrial_fibrillation", "heart_failure"), ("atrial_fibrillation", "ischaemic_stroke"), ("hypertension", "chronic_kidney_disease"), ("depression", "dementia"), ("gout", "chronic_kidney_disease"), ("copd", "heart_failure"),
         ("type2_diabetes", "fatty_liver"), ("obesity", "sleep_apnoea"), ("obesity", "type2_diabetes"), ("heart_failure", "chronic_kidney_disease"), ("myocardial_infarction", "heart_failure"), ("depression", "anxiety"), ("osteoarthritis", "obesity"), ("gout", "heart_failure"),
         ("type2_diabetes", "ischaemic_heart_disease"), ("hypothyroidism", "depression"), ("psoriasis", "type2_diabetes"), ("rheumatoid_arthritis", "osteoporosis"), ("asthma", "copd"), ("anaemia", "any_cancer"), ("venous_thromboembolism", "any_cancer"), ("type2_diabetes", "pancreatic_cancer"),
         ("gallstones", "pancreatitis"), ("fatty_liver", "cirrhosis"), ("atrial_fibrillation", "dementia"), ("hip_fracture", "dementia"), ("parkinsons_disease", "dementia"), ("cataract", "type2_diabetes"), ("sleep_apnoea", "atrial_fibrillation"),
         ("peripheral_artery_disease", "ischaemic_heart_disease"), ("aortic_stenosis", "heart_failure"), ("copd", "lung_cancer"), ("reflux_disease", "asthma"), ("migraine", "ischaemic_stroke"), ("chronic_kidney_disease", "gout"), ("erectile_dysfunction", "ischaemic_heart_disease"),
         ("polyneuropathy", "type2_diabetes"), ("carpal_tunnel", "type2_diabetes"), ("hearing_loss", "dementia"), ("delirium", "dementia"), ("pneumonia", "heart_failure"), ("urinary_tract_infection", "dementia"), ("inflammatory_bowel_disease", "colorectal_cancer")]
