"""RWE-Q v4 prompts. SETTING4 goes to every condition; CARD4 and TOOLS4 only to the tool-using agent (fold D)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gq3_common as _g
V4 = """Every question asks for a comparison or for a pattern, never for a number.
'Stronger' means further from no effect (a ratio further from 1, a difference further from 0), measured in the direction of the effect in the whole population.
A difference between two estimates counts only when it is BOTH statistically clear AND large enough to matter. Statistically clear: larger than about twice its standard error (the standard error of the difference between two
independent estimates is the square root of the sum of their squared standard errors; odds, rate and hazard ratios are compared on the log scale). Large enough: two ratios that differ by a factor of at least 1.2; biomarker effects
or changes expressed in standard deviations that differ by at least 0.08 SD; percentile gaps that differ by at least 4 percentile points; percentages of attenuation that differ by at least 5 points.
If either condition fails, answer 'no clear difference'.
For questions about how a gap develops before a diagnosis: 'the gap 6 to 4 years before' averages the yearly windows 6-5 and 5-4 years before, 'the gap 2 to 1 years before' is the yearly window 2-1 years before; a gap is present in a
period when it is larger than about twice its standard error; it 'widens' or 'narrows' when the change between the two periods is itself larger than about twice its standard error; it is 'of similar size' when both periods show a gap
in the same direction and the change is small (under 5 percentile points).
More definitions. 'Per-allele odds ratio of ever having a condition' = logistic regression of having the condition in hospital records at any time (before or after baseline) on the number of copies of the counted allele, adjusted for age,
sex and four ancestry components. 'Per-allele effect on a biomarker' = linear regression of the baseline biomarker on that allele count with the same adjustment. 'Percentage attenuation' = 100 x (1 - log hazard ratio with the candidate
added / log hazard ratio adjusted for age and sex only), with all models fitted in the same people. Subgroups (sex, age, genotype, diabetes, BMI, medication, smoking) are defined at baseline.
"""
SETTING4 = _g.SETTING3.replace("Many questions begin with a clue", V4 + "Many questions begin with a clue"); assert "never for a number" in SETTING4
CARD4 = _g.CARD3
TOOLS4 = _g.TOOLS3 + """
 genetic_effect(variant, where, biomarkers, outcomes, scale_by)   per-allele effect of one genotyped variant (an rsid such as "rs429358"): on baseline biomarkers (per_allele in the biomarker's units, per_allele_sd in SD, with se and se_sd)
                                                            and the per-allele odds ratio of EVER having each hospital-record condition (or_per_allele, ci95, se_log). biomarkers / outcomes are lists of names
 attenuation(where, outcome, exposure, mediators, adjust)   Cox hazard ratio of a 0/1 exposure expression adjusted for age and sex (hr_base), and for each candidate mediator (variable names or expressions) the percentage attenuation of the log hazard ratio
 new_user_compare(class_a, class_b, outcome, where, adjust)  first-time starters of class_a versus first-time starters of class_b after baseline: Cox hazard ratio for the outcome counted from the first prescription
 Comparing subgroups: call the same tool once with `where` set to each subgroup (e.g. where="male==1" and where="male==0"; combine with a population as "(dm==1) & (male==0)") and compare the two estimates with their standard errors or intervals."""
AGENT4 = ("You answer one question by learning from real data. You can query ONE regional population through the toolbox below. The reference answer was established in OTHER regions that you cannot query, "
          "so first work out any entity that the question describes without naming, then get the two estimates the question compares from the data, judge with their uncertainty whether they differ, and answer with the exact text of one option.")
norm = _g.norm
def grade(q, a): return float(a is not None and norm(a) == norm(q["gold"]))
