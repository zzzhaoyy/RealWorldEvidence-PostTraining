"""Text shown with every question (closed-book and with tools). Describes the cohort and the exact definitions; contains no result."""
CARD_UKB = """DATA CARD — UK Biobank (UKB).
About 502,000 UK adults aged 40-69 at the assessment visit ("baseline", 2006-2010). Hospital diagnoses, procedures and deaths are followed to 31 Oct 2022 (median 13.6 years).
Baseline variables: age (years), male (1/0), cur (current smoker), bmi, sbp (mmHg), ldl / hdl / tg (mmol/L), hba1c (mmol/mol), egfr (CKD-EPI 2021, mL/min/1.73m2), uacr (mg/g; only about 30% have a value),
crp (hs-CRP, mg/L), lpa (Lp(a), nmol/L; the assay stops at 189, higher values are missing), apob (g/L), statin (self-reported cholesterol-lowering drug, 1/0), bpmed (1/0),
dm (type 2 diabetes code, self-report or HbA1c >=48), ascvd (coronary disease, cerebrovascular disease or peripheral artery disease before baseline), mi, stroke (ischaemic), pad, chd, hf, af, cancer (all before baseline, 1/0),
recent_event (MI or ischaemic stroke 3 months to 10 years before baseline, or PAD, or self-reported MI/stroke), ckd (eGFR 15-<60, or uacr >=200 with eGFR >=60),
prs (standardised polygenic score for coronary artery disease), prs_top (top third of that score, 1/0).
Outcomes after baseline: mace = first of acute MI (ICD-10 I21-I23), ischaemic stroke (I63/I64) or cardiovascular death; mi; stroke; hf (first heart-failure admission, people with HF at baseline excluded);
as (aortic stenosis); af (first atrial fibrillation); revasc (coronary revascularisation); cvdeath; noncvdeath; death. Hospital data keep only the first date of each distinct ICD code.
"Cumulative incidence at t years" = Kaplan-Meier estimate in percent, censoring at death from other causes or end of follow-up.

NEW-USER TABLE (primary-care prescriptions, about 45% of the cohort, records to 2017): people whose FIRST prescription of a drug class is after the baseline visit and who had at least one year of earlier
prescription records. Classes: statin (biomarker LDL-C, mmol/L), glucose (any oral glucose-lowering drug; biomarker HbA1c, mmol/mol), bp (ACE inhibitor, ARB, calcium-channel blocker or thiazide; biomarker systolic BP, mmHg).
Only people with the biomarker measured in primary care both before and after the start are included. base = last value in the year before the first prescription; post = mean of values 60-365 days after;
late = mean of values in years 1-3 after; fall = base - post; pct_fall = 100*fall/base; rebound = 1 if (base - late) is less than half of fall (defined only when fall > 0 and late exists);
persist2y = 1 if the class was still being prescribed two years after the start. All baseline variables above (measured at the assessment visit, i.e. before the drug) are available.
Outcomes in this table are counted from a landmark: L1 = one year after the first prescription, L3 = three years after; people who died or had a MACE before the landmark are excluded."""

CARD_UKB2 = CARD_UKB + """

ADDITIONAL VARIABLES (v2).
Comorbidity before baseline from hospital ICD-10 codes (c_<name>, 1/0): depression, anxiety, copd, asthma, osa, gout, ra, psoriasis, ibd, nafld, hypothyroid, obesity_dx, htn, dementia, osteoporosis, migraine, epilepsy,
parkinson, vte, anaemia, lipid_dx, t1d, t2d_dx, ckd_dx, osteoarthritis, gord, alcohol, valve, cancer_dx, sleep_insomnia; n_comorb = how many of these 30. Because they come from hospital records only, conditions managed in primary care are under-counted.
First occurrence after baseline (among people free of it at baseline): dementia, depression, copd, ckd, t2d, cancer, vte, gout.
Drug history (only for the ~174,000 people whose primary-care prescription record covers baseline, gp=1): on_<class> = prescribed within the 6 months before baseline, for statin, metformin, sulfonylurea, raas (ACE inhibitor/ARB),
ccb, bblocker, thiazide, loop, aspirin, clopidogrel, warfarin, ppi, nsaid, ssri, levothyroxine, allopurinol, steroid (oral prednisolone), ezetimibe, nitrate; n_drugs = distinct ingredients prescribed in that window;
statin_years = years since the first statin prescription.
Lab trajectories from primary-care results in the six years AFTER baseline (needs >=3 results spanning >=2 years): egfr_slope (mL/min/1.73m2 per year, negative = decline), hba1c_slope (mmol/mol per year);
wt_change = percent change in weight from baseline to 4-6 years later. Outcomes with prefix L6_ are counted from a landmark six years after baseline.
Genotypes (about 458,000 people, imputed and phased): number of copies (0/1/2) of the named allele at LPA rs10455872 and rs3798220, IL6R rs2228145, PCSK9 rs11591147, HMGCR rs12916, APOE rs7412 and rs429358,
SORT1/CELSR2 rs12740374, CETP rs708272, TCF7L2 rs7903146, GLP1R rs10305492, GIPR rs1800437, 9p21 rs1333049, CRP rs1205, F5 rs6025, PNPLA3 rs738409, FTO rs9939609, LPL rs328, ABCG2 rs2231142, ACE rs4343.
"Carrier" = at least one copy. The cohort is about 94% of European ancestry. All of these variables are also available in the new-user table."""
