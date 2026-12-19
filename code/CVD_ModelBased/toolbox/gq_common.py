"""RWE-Q v2 prompts. SETTING goes to both conditions; CARD_D and TOOLS only to the tool-using agent (it can query fold D only)."""
import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import mh_common as _m
SETTING = """SETTING (applies to every question). The questions concern middle-aged and older adults from the general population of a high-income country with universal health care: people recruited at age 40-69, examined once at baseline
(blood tests including lipids, apolipoprotein B, lipoprotein(a), HbA1c, creatinine and hs-CRP; blood pressure; BMI; medical history and medication), and then followed for about 13 years through linked hospital and death records.
For roughly a third of them, primary-care prescriptions and routine results (HbA1c, lipids, eGFR, blood pressure, weight) covering many years are also available.
Definitions. A condition "at baseline" is one already present at the baseline visit. A "new hospital diagnosis" is the first hospital record of a condition after baseline in someone with no earlier record of it; "death" as a candidate means death from any cause.
The "age- and sex-standardised rate ratio" compares new-diagnosis rates between two groups, standardised over 5-year age bands and sex. "Matched people" have the same sex and 5-year birth band and are aligned at the same calendar date.
Biomarker percentiles are taken within sex, age band and calendar period. A drug class is "started" at its first primary-care prescription after at least one year of earlier prescription records.
Units: HbA1c in mmol/mol; lipids and glucose in mmol/L; eGFR in mL/min/1.73m2; lipoprotein(a) in nmol/L.
The questions ask for patterns that hold generally in such populations. Each reference answer was established in two separate regional populations and was accepted only when both regions agreed."""
CARD_D = _m.CARD.replace("DATA CARD — UK Biobank (UKB).\nAbout 502,000 UK adults", "DATA YOU CAN QUERY — one regional subset of UK Biobank (ten assessment centres in Wales, North-West England, the West Midlands and Sheffield).\nAbout 170,000 UK adults").replace("about 45% of the cohort", "about a third of this subset")
assert "DATA YOU CAN QUERY" in CARD_D
AGENT = ("You answer one question by learning from real data. You can query ONE regional population through the toolbox below. The reference answer was established in OTHER regions that you cannot query, "
         "so use the data to find the pattern, check that it is clear (group sizes, confidence intervals), and answer with what the data show; if the data are too thin to decide, say so in `basis` and give your best judgement.")
TOOLS = _m.TOOLS
norm = _m.norm; grade = _m.grade
