"""RWE-Q v3 prompts. SETTING3 goes to every condition (closed-book and with tools); CARD3 and TOOLS3 only to the tool-using agent, which can query fold D only."""
import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import mh_common as _m, gq_common as _g
from gq3_spec import GENOTYPED
SETTING3 = _g.SETTING.replace("The questions ask for patterns that hold generally", """Further definitions. A person "has a hospital record of a condition before baseline" when the condition appears in hospital in-patient records dated before the baseline visit (conditions managed only in primary care are therefore under-counted).
"Being prescribed a drug class at baseline" = a first primary-care prescription before baseline and a prescription within the 6 months before baseline (people with primary-care prescription records only); its "ratio" compares the share
in a group with the share among all other adults, standardised for age and sex. A "standardised mean difference" between two groups is the difference of means standardised over 5-year age bands and sex (first group minus second);
"in standard deviations" divides it by the SD of the variable in the population being analysed. A "percentile slope" is a person's linear slope over the six years after baseline of primary-care values expressed as percentiles for sex,
age band and calendar period (percentile points per year; at least three values spanning two or more years).
Genotypes: the number of copies (0, 1 or 2) of one "counted allele" is available for these variants (counted allele, annotation, approximate frequency): """ + GENOTYPED + """.
Many questions begin with a clue that identifies a disease, a drug class or a gene without naming it; work out the entity from medical knowledge, then answer about the population.
The questions ask for patterns that hold generally""")
assert "Genotypes: the number of copies" in SETTING3
NEWDX = ("mood_disorders (any ICD-10 F30-F39), bipolar_disorder, psychotic_disorders (any F20-F29), schizophrenia, substance_use_disorder, tobacco_use_disorder, stress_related_disorder, eating_disorder, personality_disorder, self_harm, "
         "multiple_sclerosis, motor_neuron_disease, lupus, coeliac_disease, sarcoidosis, ankylosing_spondylitis, polymyalgia_giant_cell_arteritis, hyperparathyroidism, haemochromatosis, restless_legs_or_other_movement, bronchiectasis, "
         "peripheral_neuropathy_diabetic, obstructive_uropathy, endometriosis, thyroid_cancer, melanoma, oesophageal_cancer, stomach_cancer, ovarian_cancer, heart_block_pacemaker, infective_endocarditis, pericarditis, subarachnoid_haemorrhage, "
         "retinal_vascular_occlusion, tinnitus, vertigo")
CARD3 = _g.CARD_D + f"""

ADDITIONS (v3).
More hospital-record condition names: {NEWDX}.
History flags for `where` / `high` / `low`: h_<condition> = 1 if that condition has a hospital record before baseline, 0 otherwise — available for EVERY hospital-record condition name above and in the earlier list (e.g. h_gout, h_type2_diabetes, h_breast_cancer).
More drug classes with a first-prescription date: lithium, antidementia (donepezil, memantine, rivastigmine, galantamine), dopaminergic (levodopa preparations, ropinirole, pramipexole, rotigotine), triptan, aminosalicylate (mesalazine, sulfasalazine),
iron (oral ferrous salts), nicotine_replacement (nicotine products, varenicline).
Genotype columns g_<rsid> = copies (0/1/2) of the counted allele: {GENOTYPED}. Example: "g_rs429358==2" selects people with two APOE epsilon-4 alleles.
Percentile-slope columns: <family>_pslope6 for hba1c, ldl, hdl, tg, egfr, sbp, weight."""
TOOLS3 = _m.TOOLS + """
 mean_difference(where, var, high, low)                     mean of any person-level variable (baseline biomarker: ldl, hdl, tg, apob, lpa, crp, hba1c, egfr, bmi, sbp; or a trajectory feature such as egfr_pslope6) in two strata: difference (high minus low) standardised
                                                            for age band and sex, with 95% CI, also in SD of the variable (difference_sd); `var` may be a list of variables (one call, results sorted by |difference_sd|)
 drug_use(where, top)                                       also returns, for a sub-population, each class's ratio to all other people of the same age and sex with se_log (use top=60 to see every class)"""
AGENT3 = ("You answer one question by learning from real data. You can query ONE regional population through the toolbox below. The reference answer was established in OTHER regions that you cannot query, "
          "so first work out any entity that the question describes without naming, then use the data to find the pattern, check that it is clear (group sizes, confidence intervals), and answer with what the data show; "
          "if the data are too thin to decide, say so in `basis` and give your best judgement.")
norm = _m.norm
def grade(q, a, tol=0.20):
    """label: exact option text; numeric: within +-tol of the reference (relative)."""
    if a is None: return 0.0
    if q["kind"] == "label": return float(norm(a) == norm(q["gold"]))
    try: v = float(str(a).replace("%", "").replace(",", ""))
    except Exception: return 0.0
    g = float(q["gold"]); return float(abs(v - g) <= tol * abs(g))
