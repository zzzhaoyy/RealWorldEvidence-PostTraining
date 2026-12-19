"""Shared text for the RWE-Q v1 runs: data card (closed-book and with tools) and the tool documentation (with tools only)."""
import os, sys, re, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qbank")); import data_card
DISEASES = "hypertension, ischaemic_heart_disease, myocardial_infarction, angina, heart_failure, atrial_fibrillation, ischaemic_stroke, tia, haemorrhagic_stroke, peripheral_artery_disease, aortic_stenosis, mitral_valve_disease, cardiomyopathy, venous_thromboembolism, pulmonary_embolism, aortic_aneurysm, varicose_veins, hypotension, conduction_disorder, pulmonary_hypertension, type2_diabetes, type1_diabetes, obesity, lipid_disorder, hypothyroidism, hyperthyroidism, gout, vitamin_d_deficiency, electrolyte_disorder, chronic_kidney_disease, acute_kidney_injury, kidney_stones, urinary_tract_infection, prostatic_hyperplasia, urinary_incontinence, reflux_disease, peptic_ulcer, gallstones, pancreatitis, fatty_liver, cirrhosis, diverticular_disease, inflammatory_bowel_disease, irritable_bowel, inguinal_hernia, gi_bleeding, copd, asthma, pneumonia, sleep_apnoea, pulmonary_fibrosis, dementia, parkinsons_disease, epilepsy, migraine, depression, anxiety, alcohol_disorder, delirium, polyneuropathy, carpal_tunnel, osteoarthritis, rheumatoid_arthritis, osteoporosis, back_pain, hip_fracture, cataract, glaucoma, diabetic_eye_disease, macular_degeneration, hearing_loss, psoriasis, cellulitis, anaemia, sepsis, any_cancer, colorectal_cancer, lung_cancer, breast_cancer, prostate_cancer, bladder_cancer, kidney_cancer, pancreatic_cancer, liver_cancer, skin_cancer_nonmelanoma, blood_cancer, erectile_dysfunction, insomnia, falls_syncope, pressure_ulcer, thrombocytopenia"
CLASSES = "statin, metformin, sulfonylurea, insulin, dpp4_inhibitor, glitazone, glucose (any oral glucose-lowering drug), ace_inhibitor, arb, raas (ACE inhibitor or ARB), calcium_channel_blocker, thiazide, loop_diuretic, bp (ACE inhibitor, ARB, calcium-channel blocker or thiazide), beta_blocker, aspirin, clopidogrel, warfarin, ppi, nsaid, ssri, tricyclic, mirtazapine_snri, antipsychotic, oral_steroid, inhaled_steroid, levothyroxine, allopurinol, bisphosphonate, hrt, gabapentinoid, opioid, antiepileptic, methotrexate, ezetimibe, fibrate, nitrate, digoxin, spironolactone, alpha_blocker, orlistat, benzodiazepine_z, antihistamine, colchicine, tiotropium, testosterone, breast_cancer_endocrine, finasteride, hydroxychloroquine, amiodarone"
CARD = data_card.CARD_UKB2 + f"""

ADDITIONAL DEFINITIONS (v3).
Hospital-record conditions (first occurrence, used as new diagnoses after baseline and, when recorded before baseline, as history): {DISEASES}.
"New diagnosis" of a condition = first hospital record after baseline among people without a record before; rates are per person-year; "age- and sex-standardised rate ratio" = Mantel-Haenszel over 5-year age bands and sex.
Primary-care biomarker series (measured when a clinician ordered them, 1990s-2017): hba1c (mmol/mol), glucose, ldl, hdl, tc, tg (mmol/L), egfr, sbp, dbp, weight (kg), bmi.
Drug classes with a first-prescription date (people with at least one year of earlier prescription records): {CLASSES}.
"Matched people who did not start the class / without the diagnosis" = people of the same sex and 5-year birth band, aligned at the same calendar date.
Trajectory features over the six years after baseline, from primary-care values: <family>_n6 (number of values), <family>_mean6, <family>_sd6 (within-person SD, needs >=4 values), <family>_slope6 (units per year),
<family>_pslope6 (percentile points per year, percentile taken within sex, age band and calendar period), for hba1c, ldl, hdl, tg, egfr, sbp, weight."""
TOOLS = """TOOLBOX. Each call returns aggregates only (cells under 10 people are suppressed). `where`, `high`, `low` and the values of `by` are pandas-query strings over the person variables, e.g. "dm==1 & tg>=2.3"; "all" = everyone.
Outcome columns usable inside `where`: E_<outcome> (1 = event) and T_<outcome> (years from baseline) for mace, mace4, mi, stroke, hf, af, as, revasc, death, cvdeath, noncvdeath. Baseline history flags: dm, ascvd, mi, stroke, pad, chd, hf, af, ckd, cancer and c_<name>
(c_depression, c_anxiety, c_copd, c_asthma, c_osa, c_gout, c_ra, c_psoriasis, c_ibd, c_nafld, c_hypothyroid, c_htn, c_osteoporosis, c_migraine, c_vte, c_anaemia, c_osteoarthritis, c_gord, c_alcohol, c_valve, c_cancer_dx).
An `outcome` argument can be any of the outcome names above or any hospital-record condition name.

 cohort(where)                                              size and baseline table of a population
 stat(node)                                                 {"op":"count","where":W} | {"op":"prop","where":W,"of":E} | {"op":"cuminc","where":W,"outcome":"mace","t":5,"pre":""} | {"op":"mean","where":W,"var":V} | {"op":"ratio","a":NODE,"b":NODE}
 km(where, outcome, by, times)                              Kaplan-Meier cumulative incidence with 95% CI at `times` (years), log-rank p across `by` groups {label: where}
 cox(where, outcome, exposures, adjust, landmark, split)    Cox model; exposures {label: expression}; numeric exposures are per SD; split=N also gives hazard ratios before / after year N
 competing_risk(where, outcome, t, by)                      cumulative incidence with death as a competing event (Aalen-Johansen) next to the naive Kaplan-Meier value
 rmst(where, outcome, tau, by)                              restricted mean event-free years up to tau, difference between the first two groups
 incidence_rate(where, outcome, by)                         events, person-years, rate per 1000 person-years; with two groups the standardised rate ratio
 landmark_cox(family, where, outcome, landmarks, horizon)   hazard ratio per SD of the most recent biomarker value at each landmark year
 disease_after(where, high, low, diseases_list, index, t, landmark)   for every hospital-record condition: new-diagnosis events in the `high` and `low` strata, standardised rate ratio (high/low) with CI, cumulative incidence at t years (default 10).
                                                            Without diseases_list it returns the 10 highest and 5 lowest ratios; with diseases_list (tool names, underscores) it returns exactly those. index="dx:<condition>" restarts the clock at a first
                                                            diagnosis of that condition after baseline; landmark=N starts follow-up N years after baseline (needed when strata use the *_6 trajectory features).
 comorbidity_contrast(where, high, low, diseases_list)      conditions already recorded before baseline: standardised prevalence ratio high vs low
 comorbidity(where, ref)                                    prevalence of baseline conditions vs the value expected from `ref` people of the same age and sex
 disease_order(where, a, b)                                 among people with both conditions on record: % in whom a came first (by >30 days), median gap in years
 match_to_profile(where, targets, outcomes)                 reweight a population to target baseline means, then outcomes [name, years] unweighted and weighted
 compare_matched(where_a, where_b, match_on, what)          coarsened exact matching; what = {"type":"cuminc","outcome":..,"t":..} | {"type":"mean","var":..} | {"type":"slope","family":..,"window":[0,6]}
 drug_scan(family, classes, where)                          for one biomarker: every drug class's change from the year before the first prescription to years 1-3 after, minus the change in matched non-starters (did), with CI. `classes` = list of class names (default all)
 biomarker_scan(drug_class, index, where)                   for one drug class (or index="dx:<condition>" for a first diagnosis after baseline): the same difference for weight, sbp, hba1c, ldl, hdl, tg, egfr, glucose, in raw units and in SD of each biomarker
 event_study(family, index, where, bins)                    the change bin by bin around an index ("rx:<class>" or "dx:<condition>"), starters vs matched people
 persistence(drug_class, where, by)                         % of starters still prescribed 1, 2 and 5 years after the first prescription
 time_to_target(family, drug_class, below, above, where, by)   among starters not at target before, Kaplan-Meier % reaching the target (value < below, or > above) within 1 and 2 years, per `by` group {label: where}
 drug_use(where)                                            % prescribed each class at baseline and the ratio to others of the same age and sex
 calendar_drift(family) / centiles(family, where) / centile_position(family, where, ref)   calendar drift of a biomarker; cohort centile curves by age; where a population sits on them
 slopes(family, where, axis, window, by, below, above, outcome, relative_ref)   per-person slopes (axis "baseline" | "age" | "rx:<class>"), group differences, outcomes by slope third
 subtypes(family, where, axis, grid, k, center, outcomes) / trajectory_classes(family, where, axis, grid, center)   trajectory clustering (k given / chosen by BIC): sizes, mean curves, enrichment, outcomes
 mixed_model(family, where, group, axis, window, relative_ref)   mixed model: yearly slope and slope difference for `group`
 variability(family, where, window, outcome, by)            within-person SD / CV of a biomarker, outcome by third of variability, hazard ratio per SD adjusted for the mean level
 time_in_range(family, where, window, lo, hi, by, outcome)  share of observed time with the biomarker in [lo, hi]
 cumulative_exposure(family, where, window, threshold, outcome)   time-weighted excess above a threshold and the outcome by third of that burden
 pre_event(family, outcome, where)                          biomarker percentile (for sex, age band and calendar period) in each year BEFORE a first event, cases vs matched people without the event; one biomarker per call
 locus_scan(phenotype, where, genes, compare_where)         association of a phenotype with every common variant at listed gene loci inside a population (slow)"""
def norm(s): return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()
def grade(q, a, tol=0.20):
    if a is None: return 0.0
    if q["kind"] == "label": return float(norm(a) == norm(q["gold"]))
    try: v = float(str(a).replace("%", "").replace(",", ""))
    except Exception: return 0.0
    g = float(q["gold"]); return float(abs(v - g) <= tol * abs(g))
