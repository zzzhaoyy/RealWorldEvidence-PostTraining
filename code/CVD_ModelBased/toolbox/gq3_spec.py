"""RWE-Q v3 (knowledge-first multi-hop questions on disease mechanism and subtypes, with numeric answers) — fixed tables shared by the scan and the build step. No data access here.
A v3 question starts with a KNOWLEDGE hop (a drug, a mechanism or a drug target identifies a disease, a drug class or a gene; the intermediate entity is never named) and continues with
DATA hops that need individual-level records (who gets which condition later, which biomarker differs or moves, which drugs are used), ending in a named entity and/or a number."""
from gq_spec import MARK, TRJ, FN, PF, BIO, AGG
# ---------------------------------------------------------------- knowledge hop 1: clue -> disease (tool name)
DCLUE = {
 "type2_diabetes": "the disease for which metformin is the usual first-line drug",
 "gout": "the disease for which allopurinol is the standard long-term urate-lowering treatment",
 "hypothyroidism": "the endocrine condition treated with lifelong levothyroxine",
 "hyperthyroidism": "the endocrine condition treated with carbimazole or propylthiouracil",
 "rheumatoid_arthritis": "the autoimmune joint disease in which anti-citrullinated-peptide antibodies are the characteristic serological marker",
 "copd": "the smoking-related lung disease defined by a post-bronchodilator FEV1/FVC ratio below 0.7",
 "asthma": "the airway disease for which the leukotriene-receptor antagonist montelukast is used as add-on preventer therapy",
 "depression": "the mood disorder for which sertraline is a usual first-line drug",
 "anxiety": "the group of psychiatric conditions for which buspirone is licensed",
 "osteoporosis": "the bone disease for which alendronic acid is first-line and the anti-RANKL antibody denosumab is an alternative",
 "reflux_disease": "the condition for which Nissen fundoplication is the standard operation",
 "atrial_fibrillation": "the arrhythmia in which the CHA2DS2-VASc score guides anticoagulation",
 "heart_failure": "the cardiac syndrome for which sacubitril-valsartan is licensed",
 "migraine": "the neurological condition whose acute attacks are treated with sumatriptan",
 "psoriasis": "the skin disease treated with topical calcipotriol and, when severe, with the IL-17A antibody secukinumab",
 "venous_thromboembolism": "the group of thrombotic conditions for which factor V Leiden is the commonest inherited risk factor",
 "sleep_apnoea": "the sleep disorder treated with continuous positive airway pressure",
 "osteoarthritis": "the joint disease that is the commonest reason for total knee replacement",
 "inflammatory_bowel_disease": "the group of bowel diseases treated with mesalazine and, when severe, with the integrin antibody vedolizumab",
 "epilepsy": "the neurological condition for which levetiracetam and lamotrigine are first-line drugs",
 "alcohol_disorder": "the disorder for which acamprosate and disulfiram are prescribed",
 "fatty_liver": "the liver condition that is staged non-invasively with the FIB-4 score and transient elastography and is strongly linked to the PNPLA3 I148M variant",
 "ischaemic_heart_disease": "the heart disease treated by coronary artery bypass grafting",
 "myocardial_infarction": "the acute event defined by a rise in cardiac troponin together with evidence of myocardial ischaemia",
 "ischaemic_stroke": "the acute event treated with intravenous alteplase within 4.5 hours or with mechanical thrombectomy",
 "peripheral_artery_disease": "the arterial disease diagnosed by an ankle-brachial index below 0.9",
 "parkinsons_disease": "the neurodegenerative disease treated with levodopa combined with a dopa-decarboxylase inhibitor",
 "dementia": "the syndrome for which donepezil and memantine are prescribed",
 "multiple_sclerosis": "the demyelinating disease treated with natalizumab or ocrelizumab",
 "bipolar_disorder": "the psychiatric disorder for which lithium is the classic long-term mood stabiliser",
 "schizophrenia": "the psychotic disorder for which clozapine is reserved after two other antipsychotics have failed",
 "endometriosis": "the gynaecological condition in which endometrium-like tissue grows outside the uterus",
 "coeliac_disease": "the autoimmune disease triggered by dietary gluten and detected by anti-tissue-transglutaminase antibodies",
 "type1_diabetes": "the autoimmune disease marked by anti-GAD antibodies and absolute insulin deficiency",
 "breast_cancer": "the cancer treated with tamoxifen or aromatase inhibitors",
 "prostate_cancer": "the cancer monitored with prostate-specific antigen and treated with androgen deprivation",
 "colorectal_cancer": "the cancer screened for with faecal immunochemical testing",
 "prostatic_hyperplasia": "the non-malignant condition treated with tamsulosin and finasteride",
 "gallstones": "the condition for which laparoscopic cholecystectomy is the standard operation",
 "kidney_stones": "the condition treated with extracorporeal shock-wave lithotripsy",
 "carpal_tunnel": "the condition caused by compression of the median nerve at the wrist",
 "peptic_ulcer": "the condition for which Helicobacter pylori eradication is usually curative",
 "glaucoma": "the eye disease treated with latanoprost drops to lower intraocular pressure",
 "cataract": "the eye condition treated by phacoemulsification with lens implantation",
 "chronic_kidney_disease": "the organ disease staged G1-G5 by eGFR and A1-A3 by albuminuria",
 "aortic_stenosis": "the valve disease treated by transcatheter aortic valve implantation",
 "pulmonary_fibrosis": "the lung disease treated with nintedanib or pirfenidone",
 "pancreatic_cancer": "the cancer for which CA 19-9 is the usual serum marker",
 "lung_cancer": "the cancer screened for by low-dose CT in heavy smokers",
 "liver_cancer": "the cancer for which alpha-fetoprotein is the usual serum marker and cirrhosis the main precursor",
 "cirrhosis": "the end-stage liver condition graded by the Child-Pugh score",
 "macular_degeneration": "the age-related eye disease treated with intravitreal anti-VEGF injections",
 "pulmonary_embolism": "the acute condition diagnosed by CT pulmonary angiography",
 "erectile_dysfunction": "the sexual-function condition treated with sildenafil",
 "motor_neuron_disease": "the neurodegenerative disease treated with riluzole",
 "melanoma": "the skin cancer treated with BRAF inhibitors when it carries the V600E mutation",
 "oesophageal_cancer": "the cancer for which Barrett's metaplasia is the precursor lesion",
 "ovarian_cancer": "the cancer monitored with CA-125 and treated with PARP inhibitors in BRCA mutation carriers",
 "haemochromatosis": "the iron-overload disease usually caused by homozygosity for HFE C282Y",
 "polymyalgia_giant_cell_arteritis": "the pair of related inflammatory conditions of older adults treated with long courses of prednisolone, one of which threatens sight"}
# diseases used as a BASELINE history (hospital record before baseline): flag h_<name>==1
KD = [d for d in DCLUE if d not in ("dementia", "chronic_kidney_disease", "aortic_stenosis", "pulmonary_fibrosis", "pancreatic_cancer", "lung_cancer", "liver_cancer", "cirrhosis", "macular_degeneration", "pulmonary_embolism",
                                    "erectile_dysfunction", "motor_neuron_disease", "oesophageal_cancer", "ovarian_cancer", "polymyalgia_giant_cell_arteritis", "parkinsons_disease")]
# diseases large enough to be split into subtypes
KDBIG = ["type2_diabetes", "ischaemic_heart_disease", "myocardial_infarction", "atrial_fibrillation", "osteoarthritis", "asthma", "reflux_disease", "hypothyroidism", "depression", "breast_cancer", "gallstones", "cataract", "carpal_tunnel",
         "peptic_ulcer", "venous_thromboembolism", "inflammatory_bowel_disease", "osteoporosis", "prostatic_hyperplasia", "copd", "heart_failure", "rheumatoid_arthritis", "sleep_apnoea", "epilepsy", "alcohol_disorder", "kidney_stones",
         "prostate_cancer", "colorectal_cancer", "endometriosis", "type1_diabetes", "ischaemic_stroke"]
flag = lambda d: f"h_{d}==1"
# conditions that are the same thing as (or defined by) another one: never offered as candidates when that one is the exposure
_G = [{"mood_disorders", "depression", "bipolar_disorder"}, {"psychotic_disorders", "schizophrenia"}, {"ischaemic_heart_disease", "myocardial_infarction", "angina"}, {"venous_thromboembolism", "pulmonary_embolism"},
      {"type2_diabetes", "type1_diabetes", "diabetic_eye_disease", "peripheral_neuropathy_diabetic"}, {"conduction_disorder", "heart_block_pacemaker"}, {"substance_use_disorder", "tobacco_use_disorder"}, {"gallstones", "pancreatitis"},
      {"fatty_liver", "cirrhosis"}, {"alcohol_disorder", "substance_use_disorder"}, {"prostatic_hyperplasia", "obstructive_uropathy"}, {"asthma", "copd"}, {"ischaemic_stroke", "tia"}, {"anxiety", "stress_related_disorder"}]
CANCERS = ["colorectal_cancer", "lung_cancer", "breast_cancer", "prostate_cancer", "bladder_cancer", "kidney_cancer", "pancreatic_cancer", "liver_cancer", "blood_cancer", "thyroid_cancer", "melanoma", "oesophageal_cancer", "stomach_cancer", "ovarian_cancer", "skin_cancer_nonmelanoma"]
def related(d):
    out = {d}
    for g in _G:
        if d in g: out |= g
    if d in CANCERS: out.add("any_cancer")
    if d == "any_cancer": out |= set(CANCERS)
    return out
DROP = {"tobacco_use_disorder", "substance_use_disorder", "lipid_disorder", "obesity", "restless_legs_or_other_movement", "peripheral_neuropathy_diabetic", "vitamin_d_deficiency"}   # administrative / lifestyle codes: never candidates
def outcomes(all_names, excl=()): return [d for d in all_names if d not in DROP and d not in excl]
# classes that treat the disease itself (not offered as candidates in "which other drug class is over-used")
IND = {"type2_diabetes": ["metformin", "sulfonylurea", "insulin", "dpp4_inhibitor", "glitazone"], "type1_diabetes": ["insulin", "metformin"], "gout": ["allopurinol", "colchicine", "nsaid"], "hypothyroidism": ["levothyroxine"],
       "rheumatoid_arthritis": ["methotrexate", "hydroxychloroquine", "oral_steroid", "nsaid", "aminosalicylate"], "copd": ["tiotropium", "inhaled_steroid", "oral_steroid"], "asthma": ["inhaled_steroid", "oral_steroid"],
       "depression": ["ssri", "tricyclic", "mirtazapine_snri", "lithium", "antipsychotic"], "anxiety": ["ssri", "benzodiazepine_z", "mirtazapine_snri", "tricyclic", "gabapentinoid"], "osteoporosis": ["bisphosphonate", "hrt"], "reflux_disease": ["ppi"],
       "peptic_ulcer": ["ppi"], "atrial_fibrillation": ["warfarin", "digoxin", "amiodarone", "beta_blocker", "calcium_channel_blocker"], "heart_failure": ["loop_diuretic", "spironolactone", "ace_inhibitor", "arb", "beta_blocker", "digoxin"],
       "migraine": ["triptan", "beta_blocker", "tricyclic", "antiepileptic"], "psoriasis": ["methotrexate"], "venous_thromboembolism": ["warfarin"], "osteoarthritis": ["nsaid", "opioid"], "inflammatory_bowel_disease": ["aminosalicylate", "oral_steroid"],
       "epilepsy": ["antiepileptic", "benzodiazepine_z"], "ischaemic_heart_disease": ["statin", "aspirin", "clopidogrel", "nitrate", "beta_blocker", "ace_inhibitor", "ezetimibe", "calcium_channel_blocker"],
       "myocardial_infarction": ["statin", "aspirin", "clopidogrel", "nitrate", "beta_blocker", "ace_inhibitor", "ezetimibe"], "ischaemic_stroke": ["statin", "aspirin", "clopidogrel", "ace_inhibitor", "thiazide", "calcium_channel_blocker"],
       "peripheral_artery_disease": ["statin", "aspirin", "clopidogrel"], "bipolar_disorder": ["lithium", "antipsychotic", "antiepileptic", "ssri", "mirtazapine_snri", "benzodiazepine_z"],
       "schizophrenia": ["antipsychotic", "benzodiazepine_z"], "breast_cancer": ["breast_cancer_endocrine"], "prostatic_hyperplasia": ["alpha_blocker", "finasteride"], "prostate_cancer": [], "multiple_sclerosis": ["gabapentinoid", "oral_steroid"],
       "alcohol_disorder": [], "sleep_apnoea": [], "endometriosis": ["hrt", "nsaid"], "coeliac_disease": ["iron"], "hyperthyroidism": ["beta_blocker", "levothyroxine"], "fatty_liver": []}
# ---------------------------------------------------------------- knowledge hop 2: mechanism / member -> drug class (tool name)
CCLUE = {
 "statin": "the drug class that inhibits HMG-CoA reductase", "metformin": "the biguanide that is the usual first-line glucose-lowering drug",
 "sulfonylurea": "the glucose-lowering class that closes ATP-sensitive potassium channels on pancreatic beta cells", "dpp4_inhibitor": "the glucose-lowering class to which sitagliptin belongs",
 "glitazone": "the glucose-lowering class of PPAR-gamma agonists", "ace_inhibitor": "the blood-pressure-lowering class to which ramipril belongs", "arb": "the class that blocks the angiotensin II type 1 receptor",
 "calcium_channel_blocker": "the blood-pressure-lowering class to which amlodipine belongs", "thiazide": "the diuretic class that inhibits the sodium-chloride cotransporter in the distal convoluted tubule",
 "loop_diuretic": "the diuretic class that inhibits the Na-K-2Cl cotransporter in the loop of Henle", "beta_blocker": "the class to which bisoprolol belongs", "alpha_blocker": "the class of alpha-1 adrenoceptor antagonists to which doxazosin and tamsulosin belong",
 "spironolactone": "the class of mineralocorticoid-receptor antagonists", "warfarin": "the oral anticoagulant that inhibits vitamin K epoxide reductase", "ppi": "the class that irreversibly inhibits the gastric H+/K+ ATPase",
 "nsaid": "the analgesic class of non-selective cyclo-oxygenase inhibitors to which naproxen and ibuprofen belong", "ssri": "the antidepressant class to which sertraline and citalopram belong", "tricyclic": "the antidepressant class to which amitriptyline belongs",
 "antipsychotic": "the drug class that acts mainly by blocking dopamine D2 receptors", "oral_steroid": "oral glucocorticoids of the kind used for polymyalgia rheumatica (prednisolone)", "levothyroxine": "the synthetic form of thyroxine",
 "allopurinol": "the xanthine-oxidase inhibitor that is first-line urate-lowering therapy", "bisphosphonate": "the class to which alendronic acid belongs", "hrt": "systemic oestrogen-based therapy for menopausal symptoms",
 "gabapentinoid": "the class of alpha-2-delta calcium-channel-subunit ligands used for neuropathic pain", "opioid": "the analgesic class of mu-opioid receptor agonists", "methotrexate": "the antifolate that is the anchor disease-modifying drug in rheumatoid arthritis",
 "ezetimibe": "the drug that blocks intestinal cholesterol absorption through NPC1L1", "fibrate": "the lipid-modifying class of PPAR-alpha agonists", "digoxin": "the cardiac glycoside that inhibits the Na+/K+ ATPase",
 "orlistat": "the gastrointestinal lipase inhibitor used for weight loss", "colchicine": "the microtubule inhibitor used for acute gout", "tiotropium": "the long-acting muscarinic antagonist inhaler that was the first of its class for COPD",
 "breast_cancer_endocrine": "the endocrine drugs for breast cancer that block the oestrogen receptor or inhibit aromatase", "finasteride": "the class of 5-alpha-reductase inhibitors", "hydroxychloroquine": "the antimalarial used as a disease-modifying drug in lupus and rheumatoid arthritis",
 "amiodarone": "the iodine-containing class III antiarrhythmic", "lithium": "the alkali-metal salt used as a mood stabiliser, which needs serum-level monitoring", "antidementia": "the drugs licensed for Alzheimer's dementia (acetylcholinesterase inhibitors and memantine)",
 "dopaminergic": "the drugs that replace or mimic dopamine in Parkinson's disease", "triptan": "the class of 5-HT1B/1D agonists for acute migraine", "aminosalicylate": "the 5-aminosalicylates used in ulcerative colitis",
 "iron": "oral ferrous salts", "nicotine_replacement": "the smoking-cessation drugs (nicotine replacement and varenicline)", "aspirin": "the antiplatelet drug that irreversibly acetylates cyclo-oxygenase-1",
 "clopidogrel": "the thienopyridine antiplatelet drug that blocks the platelet P2Y12 receptor", "nitrate": "the anti-anginal class that releases nitric oxide", "antiepileptic": "the class to which sodium valproate, carbamazepine and lamotrigine belong",
 "benzodiazepine_z": "the hypnotic and anxiolytic drugs that act at the GABA-A receptor (benzodiazepines and Z-drugs)", "antihistamine": "the class of H1-receptor antagonists", "inhaled_steroid": "the inhaled glucocorticoids used as asthma preventers",
 "testosterone": "the androgen given as replacement therapy for male hypogonadism", "mirtazapine_snri": "the antidepressants mirtazapine, venlafaxine and duloxetine", "insulin": "the peptide hormone injected to lower glucose"}
# ---------------------------------------------------------------- knowledge hop 3: drug target / mechanism -> gene -> genotyped variant
# key: (high, low, clue for the gene, wording of the contrast, gene label for the report)
KG = {
 "PCSK9": ("g_rs11591147>=1", "g_rs11591147==0", "the gene encoding the circulating protein that is neutralised by evolocumab and alirocumab", "carry at least one copy of the counted allele of the variant genotyped in that gene", "carry no copy"),
 "HMGCR": ("g_rs12916==2", "g_rs12916==0", "the gene encoding the enzyme that statins inhibit", "carry two copies of the counted allele of the variant genotyped in that gene", "carry no copy"),
 "LPA": ("g_rs10455872>=1", "g_rs10455872==0", "the gene whose messenger RNA is the target of pelacarsen and olpasiran", "carry at least one copy of the counted allele of the more common of the two variants genotyped in that gene", "carry no copy of it"),
 "IL6R": ("g_rs2228145==2", "g_rs2228145==0", "the gene encoding the receptor that tocilizumab blocks", "carry two copies of the counted allele of the variant genotyped in that gene", "carry no copy"),
 "CETP": ("g_rs708272==2", "g_rs708272==0", "the gene encoding the plasma protein that anacetrapib and obicetrapib inhibit", "carry two copies of the counted allele of the variant genotyped in that gene", "carry no copy"),
 "APOE4": ("g_rs429358==2", "g_rs429358==0 & g_rs7412==0", "the apolipoprotein gene whose common isoforms are called epsilon-2, epsilon-3 and epsilon-4", "carry two epsilon-4 alleles", "are epsilon-3 homozygotes (no epsilon-4 and no epsilon-2 allele)"),
 "APOE2": ("g_rs7412>=1 & g_rs429358==0", "g_rs429358==0 & g_rs7412==0", "the apolipoprotein gene whose common isoforms are called epsilon-2, epsilon-3 and epsilon-4", "carry at least one epsilon-2 allele and no epsilon-4 allele", "are epsilon-3 homozygotes (no epsilon-4 and no epsilon-2 allele)"),
 "SORT1": ("g_rs12740374==2", "g_rs12740374==0", "the chromosome 1p13 locus at which a non-coding variant creates a C/EBP binding site and raises hepatic sortilin expression", "carry two copies of the counted allele of the variant genotyped at that locus", "carry no copy"),
 "GLP1R": ("g_rs10305492>=1", "g_rs10305492==0", "the gene encoding the receptor that semaglutide and liraglutide activate", "carry at least one copy of the counted allele of the variant genotyped in that gene", "carry no copy"),
 "TCF7L2": ("g_rs7903146==2", "g_rs7903146==0", "the transcription-factor gene that carries the common variant with the largest effect on type 2 diabetes risk in Europeans", "carry two copies of the counted allele of the variant genotyped in that gene", "carry no copy"),
 "CRP": ("g_rs1205==2", "g_rs1205==0", "the gene encoding the acute-phase protein measured by the hs-CRP assay", "carry two copies of the counted allele of the variant genotyped in that gene", "carry no copy"),
 "ACE": ("g_rs4343==2", "g_rs4343==0", "the gene encoding the enzyme that ramipril inhibits", "carry two copies of the counted allele of the variant genotyped in that gene", "carry no copy"),
 "GIPR": ("g_rs1800437==2", "g_rs1800437==0", "the gene encoding the receptor, other than the GLP-1 receptor, that tirzepatide activates", "carry two copies of the counted allele of the variant genotyped in that gene", "carry no copy"),
 "9p21": ("g_rs1333049==2", "g_rs1333049==0", "the chromosome 9 locus near CDKN2A/CDKN2B that was the first common-variant locus found for coronary artery disease", "carry two copies of the counted allele of the variant genotyped at that locus", "carry no copy"),
 "FTO": ("g_rs9939609==2", "g_rs9939609==0", "the gene in which the first common variant robustly associated with obesity was found in 2007", "carry two copies of the counted allele of the variant genotyped in that gene", "carry no copy"),
 "PNPLA3": ("g_rs738409==2", "g_rs738409==0", "the gene whose I148M variant is the strongest common genetic determinant of liver fat", "carry two copies of the counted allele of the variant genotyped in that gene", "carry no copy"),
 "ABCG2": ("g_rs2231142>=1", "g_rs2231142==0", "the gene encoding the urate-exporting transporter BCRP", "carry at least one copy of the counted allele of the variant genotyped in that gene", "carry no copy"),
 "ABO": ("g_rs505922==0", "g_rs505922==2", "the gene that determines the ABO blood group", "carry no copy of the counted (O-tagging) allele of the variant genotyped in that gene, i.e. have two non-O alleles", "carry two copies (blood group O)"),
 "F5": ("g_rs6025>=1", "g_rs6025==0", "the clotting-factor gene whose 'Leiden' variant causes resistance to activated protein C", "carry at least one copy of the counted allele of the variant genotyped in that gene", "carry no copy"),
 "APOA5": ("g_rs662799<=1", "g_rs662799==2", "the apolipoprotein gene in the APOA1/C3/A4 cluster whose promoter variant -1131T>C raises triglycerides", "carry fewer than two copies of the counted (common) allele of the variant genotyped in that gene, i.e. at least one minor allele", "carry two copies"),
 "LPL": ("g_rs328>=1", "g_rs328==0", "the gene encoding the endothelial enzyme that hydrolyses triglycerides in chylomicrons and VLDL", "carry at least one copy of the counted allele of the variant genotyped in that gene", "carry no copy"),
 "LDLR": ("g_rs6511720>=1", "g_rs6511720==0", "the gene encoding the hepatic receptor whose loss-of-function mutations are the commonest cause of familial hypercholesterolaemia", "carry at least one copy of the counted allele of the variant genotyped in that gene", "carry no copy")}
GENOTYPED = ("PCSK9 rs11591147 (T, 46Leu, 0.017); HMGCR rs12916 (C, 0.40); LPA rs10455872 (G, 0.079) and rs3798220 (C, 0.018); IL6R rs2228145 (C, 358Ala, 0.41); CETP rs708272 (A, TaqIB B2, 0.43); APOE rs429358 (C = epsilon-4, 0.15) and rs7412 (T = epsilon-2, 0.08); "
             "SORT1/CELSR2 1p13 rs12740374 (T, 0.22); GLP1R rs10305492 (A, 316Thr, 0.016); TCF7L2 rs7903146 (T, 0.29); CRP rs1205 (T, 0.33); ACE rs4343 (A, 0.48); GIPR rs1800437 (C, 354Gln, 0.19); 9p21 rs1333049 (C, 0.48); FTO rs9939609 (A, 0.39); "
             "PNPLA3 rs738409 (G, 148Met, 0.22); ABCG2 rs2231142 (T, 141Lys, 0.11); ABO rs505922 (T, tags blood group O, 0.68); F5 rs6025 (T, factor V Leiden, 0.023); APOA5 rs662799 (A, the common allele, 0.94); LPL rs328 (G, 447Ter, 0.10); LDLR rs6511720 (T, 0.12)")
GCTX = {"": "all", " who have type 2 diabetes at baseline": "dm==1", " with a BMI of 30 or more": "bmi>=30", " with a BMI below 25": "bmi<25", " aged 60 or older at baseline": "age>=60", " who are men": "male==1", " who are women": "male==0",
        " who report taking cholesterol-lowering medication at baseline": "statin==1", " who do not take cholesterol-lowering medication at baseline": "statin==0", " with atherosclerotic cardiovascular disease at baseline": "ascvd==1", " who are current smokers": "cur==1"}
# baseline biomarkers compared between groups: column -> (name, unit)
GV = {"ldl": ("LDL-C", "mmol/L"), "hdl": ("HDL-C", "mmol/L"), "tg": ("triglycerides", "mmol/L"), "apob": ("apolipoprotein B", "g/L"), "lpa": ("lipoprotein(a)", "nmol/L"), "crp": ("hs-CRP", "mg/L"), "hba1c": ("HbA1c", "mmol/mol"),
      "egfr": ("eGFR", "mL/min/1.73m2"), "bmi": ("BMI", "kg/m2"), "sbp": ("systolic blood pressure", "mmHg")}
# percentile slopes over the six years after baseline (primary-care values): column -> name
TV = {f + "_pslope6": FN[f][0] for f in ("hba1c", "ldl", "hdl", "tg", "egfr", "sbp", "weight")}
def v1_specs(): return [dict(key=f"{d}||{mk}", dis=d, mark=mk, where=flag(d), high=v[0], low=v[1], excl=sorted(set(v[4]) | related(d))) for d in KDBIG for mk, v in MARK.items()
                        if not (mk in ("hba1c", "glyc_tg") and d in ("type2_diabetes", "type1_diabetes")) and not (mk == "hba1c_dm" and d not in ("type2_diabetes", "type1_diabetes"))]
def v5_specs(): return [dict(key=f"{d}||{tk}", dis=d, trj=tk, where=flag(d), high=v[1], low=v[2], excl=sorted(set(v[6]) | related(d))) for d in KDBIG for tk, v in TRJ.items()]
def vg_specs(): return [dict(key=f"{g}||{cw}", gene=g, ctx=cn, where=cw, high=v[0], low=v[1]) for g, v in KG.items() for cn, cw in GCTX.items()]
# ---------------------------------------------------------------- subtypes of large diseases under the cohort's broad baseline definition (flag, how the question describes "having it", clue)
KDWIDE = {
 "type2_diabetes": ("dm==1", "have it at baseline (the cohort's baseline flag: diagnosis code, self-report or HbA1c of 48 mmol/mol or more)", DCLUE["type2_diabetes"]),
 "ischaemic_heart_disease": ("chd==1", "have it at baseline (the cohort's baseline flag for that disease)", DCLUE["ischaemic_heart_disease"]),
 "myocardial_infarction": ("mi==1", "have had it before baseline (the cohort's baseline flag for that event)", DCLUE["myocardial_infarction"]),
 "atrial_fibrillation": ("af==1", "have it at baseline (the cohort's baseline flag for that disease)", DCLUE["atrial_fibrillation"]),
 "heart_failure": ("hf==1", "have it at baseline (the cohort's baseline flag for that disease)", DCLUE["heart_failure"]),
 "chronic_kidney_disease": ("ckd==1", "have it at baseline (the cohort's baseline flag: eGFR 15-59 or albuminuria)", DCLUE["chronic_kidney_disease"]),
 "peripheral_artery_disease": ("pad==1", "have it at baseline (the cohort's baseline flag for that disease)", DCLUE["peripheral_artery_disease"]),
 "hypertension": ("c_htn==1 | bpmed==1", "have it at baseline (a hospital diagnosis or blood-pressure-lowering treatment)", "the condition for which amlodipine or ramipril is the usual first-line drug"),
 "obesity": ("bmi>=30", "have it at baseline (BMI of 30 or more)", "the condition for which orlistat and semaglutide 2.4 mg are licensed"),
 "any_cancer": ("cancer==1", "have had it before baseline (the cohort's baseline flag for any malignancy)", "the disease group treated with cytotoxic chemotherapy, radiotherapy or immune-checkpoint inhibitors")}
_SKIP = {("obesity", "bmi"), ("chronic_kidney_disease", "egfr"), ("hypertension", "sbp"), ("type2_diabetes", "hba1c"), ("type2_diabetes", "glyc_tg")}
def w1_specs(): return [dict(key=f"W:{d}||{mk}", dis=d, mark=mk, where=w[0], high=v[0], low=v[1], excl=sorted(set(v[4]) | related(d))) for d, w in KDWIDE.items() for mk, v in MARK.items()
                        if (d, mk) not in _SKIP and not (mk == "hba1c_dm" and d != "type2_diabetes")]
def w5_specs(): return [dict(key=f"W:{d}||{tk}", dis=d, trj=tk, where=w[0], high=v[1], low=v[2], excl=sorted(set(v[6]) | related(d))) for d, w in KDWIDE.items() for tk, v in TRJ.items()
                        if not (d == "obesity" and tk.startswith("wt_")) and not (d == "chronic_kidney_disease" and tk == "egfr_decl") and not (d == "hypertension" and tk.startswith("sbp_"))]
