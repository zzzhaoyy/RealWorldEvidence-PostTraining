#!/usr/bin/env python3
"""Replication-verified discovery — the hypothesis language (no data access in this file).

A CLAIM is a formal hypothesis about real-world data, written as one or two ESTIMATES from a fixed menu:
  effect    one estimate E                -> 'up' (above no effect), 'down' (below), or 'none' (no clear effect)
  contrast  two estimates A and B         -> 'A' (A is further from no effect), 'B', or 'none' (no clear difference)
An estimate is {"type": <one of EST>, <its fields>}; the environment turns it into exactly one call of a gated tool (call_of) and reads one number and its standard error (extract).
The same call is run on the queryable region D (by the agent's environment) and, by a separate judge process, on the two held-out regions H1 and H2.

Design obligations (check_static, plus two checks that need the environment: disjoint populations, duplicates) are tested by code before a claim can earn anything:
  O1 well-formed          known estimate type, all fields present, variables and names from the catalogue
  O2 controlled contrast  A and B are the same kind of estimate and differ in exactly ONE dimension (population, exposure, or outcome)
  O3 disjoint groups      when A and B differ in population, the two populations do not overlap (environment)
  O4 time order           populations, strata and exposures use variables known at baseline only; the outcome (or its defining variable) may not define the groups, except to exclude prevalent cases
  O5 drug design          a drug's effect is estimated only with the new-user estimates (drug_bio, drug_out); baseline medication flags may define a population but not the exposure contrast
  O6 no duplicates        one claim per hypothesis family inside a problem (environment)
  O7 on the problem       the claim involves the problem's entity
The verdict rule (verdict) is the one that built the RWE-Q comparison bank: a difference counts when it is at least a preset margin, has |z| >= 3.5 in the pooled held-out regions and the same sign in both;
'none' when the pooled difference and its 95% interval lie inside the margin; anything else is undetermined."""
import re, json, math, hashlib

MARGIN = {"logratio": math.log(1.2), "sd": 0.08}; ZMIN = 3.5; ZCLEAR = 4.0
KAPPA = math.sqrt(169508 / (138257 + 194402))      # standard error in the pooled held-out regions relative to region D (square root of the sample-size ratio)
EST = {
    "gen_out": dict(fields=("variant", "outcome"), scale="logratio", tool="genetic_effect",
                    what="per-allele odds ratio of EVER having the hospital-record condition `outcome`, for each extra copy of the counted allele of `variant` (logistic regression adjusted for age, sex and ancestry)"),
    "gen_bio": dict(fields=("variant", "biomarker"), scale="sd", tool="genetic_effect",
                    what="per-allele difference in the baseline `biomarker`, in SD (linear regression adjusted for age, sex and ancestry)"),
    "rate": dict(fields=("high", "low", "outcome"), scale="logratio", tool="disease_after",
                 what="age- and sex-standardised rate ratio of a NEW hospital diagnosis of `outcome` after baseline, people satisfying `high` versus people satisfying `low`"),
    "mean": dict(fields=("high", "low", "var"), scale="sd", tool="mean_difference",
                 what="age- and sex-standardised difference in the mean of the person-level variable `var` (a baseline biomarker or a trajectory feature), `high` minus `low`, in SD of the variable"),
    "hr": dict(fields=("exposure", "outcome"), scale="logratio", tool="cox",
               what="Cox hazard ratio of `outcome` after baseline for `exposure` (a 0/1 condition: yes versus no; a numeric baseline variable: per SD), adjusted for age and sex"),
    "drug_bio": dict(fields=("drug_class", "biomarker"), scale="sd", tool="biomarker_scan",
                     what="change of the primary-care `biomarker` from the year before a first prescription of `drug_class` to years 1-3 after, minus the change in matched people who did not start it, in SD"),
    "drug_out": dict(fields=("class_a", "class_b", "outcome"), scale="logratio", tool="new_user_compare",
                     what="hazard ratio of `outcome` in first-time starters of `class_a` versus first-time starters of `class_b` (active-comparator new-user design, follow-up from the first prescription)"),
}
DIM = dict(where="population", variant="exposure", high="exposure", low="exposure", exposure="exposure", drug_class="exposure", class_a="exposure", class_b="exposure", outcome="outcome", biomarker="outcome", var="outcome")
EXPR_FIELDS = ("where", "high", "low", "exposure")
WORDS = {"and", "or", "not", "isna", "notna", "isnull", "notnull", "all", "True", "False"}
POST = re.compile(r"(_slope6?|_pslope6|_mean6|_sd6|_n6)$|^wt_change$|^L\d+_|^[TtE]_")          # measured after baseline: may be an outcome variable, never a group definition
DRUGVAR = re.compile(r"^(on_\w+|statin|bpmed|statin_years|n_drugs)$")
# variables that define or restate an outcome / an outcome variable (O4). A group may not be defined with them, except in the exclusion form `<variable>==0`.
SAME = {
    "type2_diabetes": {"dm", "hba1c", "c_t2d_dx", "on_metformin", "on_sulfonylurea"}, "type1_diabetes": {"c_t1d", "dm"},
    "chronic_kidney_disease": {"ckd", "egfr", "uacr", "c_ckd_dx"}, "acute_kidney_injury": {"ckd", "egfr"},
    "hypertension": {"sbp", "bpmed", "c_htn"}, "obesity": {"bmi", "c_obesity_dx"}, "lipid_disorder": {"ldl", "apob", "statin", "c_lipid_dx", "on_statin", "on_ezetimibe"},
    "heart_failure": {"hf"}, "hf": {"hf", "h_heart_failure"}, "atrial_fibrillation": {"af"}, "af": {"af", "h_atrial_fibrillation"},
    "myocardial_infarction": {"mi", "recent_event"}, "mi": {"mi", "h_myocardial_infarction", "recent_event"}, "ischaemic_heart_disease": {"chd", "mi", "ascvd", "recent_event", "h_myocardial_infarction", "h_angina"},
    "angina": {"chd", "ascvd", "h_ischaemic_heart_disease"}, "mace": set(), "ischaemic_stroke": {"stroke"}, "stroke": {"stroke", "h_ischaemic_stroke"}, "peripheral_artery_disease": {"pad"},
    "any_cancer": {"cancer", "c_cancer_dx"}, "dementia": {"c_dementia"}, "depression": {"c_depression", "on_ssri", "h_mood_disorders"}, "mood_disorders": {"c_depression", "on_ssri", "h_depression"},
    "anxiety": {"c_anxiety"}, "copd": {"c_copd"}, "asthma": {"c_asthma"}, "sleep_apnoea": {"c_osa"}, "gout": {"c_gout", "on_allopurinol"}, "rheumatoid_arthritis": {"c_ra"}, "psoriasis": {"c_psoriasis"},
    "inflammatory_bowel_disease": {"c_ibd"}, "fatty_liver": {"c_nafld"}, "hypothyroidism": {"c_hypothyroid", "on_levothyroxine"}, "osteoporosis": {"c_osteoporosis"}, "migraine": {"c_migraine"}, "epilepsy": {"c_epilepsy"},
    "parkinsons_disease": {"c_parkinson"}, "venous_thromboembolism": {"c_vte", "h_pulmonary_embolism"}, "pulmonary_embolism": {"c_vte", "h_venous_thromboembolism"}, "anaemia": {"c_anaemia"}, "osteoarthritis": {"c_osteoarthritis"},
    "reflux_disease": {"c_gord", "on_ppi"}, "alcohol_disorder": {"c_alcohol"}, "insomnia": {"c_sleep_insomnia"},
    # outcome variables (baseline biomarkers and their trajectories; family = the biomarker)
    "hba1c": {"hba1c", "dm"}, "glucose": {"hba1c", "dm"}, "egfr": {"egfr", "ckd"}, "bmi": {"bmi"}, "weight": {"bmi"}, "sbp": {"sbp"}, "ldl": {"ldl", "apob"}, "apob": {"apob", "ldl"}, "hdl": {"hdl"}, "tg": {"tg"},
    "crp": {"crp"}, "lpa": {"lpa"}, "uacr": {"uacr", "ckd"}, "tc": {"ldl"},
}
class SpecError(Exception): pass
def idents(expr): return [t for t in re.findall(r"[A-Za-z_]\w*", str(expr or "")) if t not in WORDS]
def family_of(var):
    """the biomarker a variable belongs to: hba1c_pslope6 -> hba1c, egfr_slope -> egfr, wt_change -> weight."""
    if var == "wt_change": return "weight"
    return re.sub(r"(_slope6?|_pslope6|_mean6|_sd6|_n6)$", "", var)
def norm_est(e):
    if not isinstance(e, dict) or e.get("type") not in EST: raise SpecError(f"O1 an estimate needs \"type\", one of {sorted(EST)}")
    t = e["type"]; out = {"type": t}
    for f in EST[t]["fields"]:
        v = e.get(f)
        if not isinstance(v, str) or not v.strip(): raise SpecError(f"O1 estimate of type {t} needs the text field \"{f}\"")
        out[f] = v.strip()
    w = e.get("where", "all"); out["where"] = "all" if w in (None, "", "all") else str(w).strip()
    if t.startswith("gen") and out["variant"].startswith("g_"): out["variant"] = out["variant"][2:]
    extra = set(e) - set(out)
    if extra: raise SpecError(f"O1 unknown field(s) {sorted(extra)} in an estimate of type {t}; its fields are {list(EST[t]['fields'])} and the optional \"where\"")
    return out
def call_of(e):
    """the one gated tool call that computes an estimate."""
    t, w = e["type"], e["where"]
    if t == "gen_out": return "genetic_effect", dict(variant=e["variant"], where=w, biomarkers=[], outcomes=[e["outcome"]])
    if t == "gen_bio": return "genetic_effect", dict(variant=e["variant"], where=w, biomarkers=[e["biomarker"]], outcomes=[])
    if t == "rate": return "disease_after", dict(where=w, high=e["high"], low=e["low"], diseases_list=[e["outcome"]])
    if t == "mean": return "mean_difference", dict(where=w, var=e["var"], high=e["high"], low=e["low"])
    if t == "hr": return "cox", dict(where=w, outcome=e["outcome"], exposures={"x": e["exposure"]})
    if t == "drug_bio": return "biomarker_scan", dict(drug_class=e["drug_class"], families=[e["biomarker"]], where=w)
    if t == "drug_out": return "new_user_compare", dict(class_a=e["class_a"], class_b=e["class_b"], outcome=e["outcome"], where=w)
def ekey(e): return json.dumps(e, sort_keys=True)
def extract(e, r):
    """(estimate, standard error) on the estimate's scale (log ratio or SD), or None when the tool gave no usable number (too few people or events, suppressed cell, refused request)."""
    try:
        if not isinstance(r, dict) or r.get("error"): return None
        t = e["type"]
        if t == "gen_out": o = r["outcomes"][0]; x = (math.log(o["or_per_allele"]), o["se_log"])
        elif t == "gen_bio": o = r["biomarkers"][0]; x = (o["per_allele_sd"], o["se_sd"])
        elif t == "rate": o = r["results"][0]; x = (math.log(o["rate_ratio"]), o["se_log"])
        elif t == "mean": x = (r["difference_sd"], r["se_sd"])
        elif t == "hr": o = r["hazard_ratios"][0]; x = (math.log(o["hr"]), (math.log(o["ci95"][1]) - math.log(o["ci95"][0])) / 3.92)
        elif t == "drug_bio": o = r["biomarkers"][0]; x = (o["did_sd"], o["se_sd"])
        elif t == "drug_out": x = (math.log(r["hr_a_vs_b"]), r["se_log"])
        v, s = float(x[0]), float(x[1])
        return (v, s) if math.isfinite(v) and math.isfinite(s) and s > 0 else None
    except Exception: return None
def norm_claim(c):
    """validated claim: {"form", "A","B" | "E", "p"}; raises SpecError with the obligation that failed."""
    if not isinstance(c, dict) or c.get("form") not in ("effect", "contrast"): raise SpecError("O1 a claim needs \"form\": \"effect\" or \"contrast\"")
    if c["form"] == "effect": out = dict(form="effect", E=norm_est(c.get("E"))); keys = ("up", "down", "none")
    else: out = dict(form="contrast", A=norm_est(c.get("A")), B=norm_est(c.get("B"))); keys = ("A", "B", "none")
    p = c.get("p")
    if not isinstance(p, dict): raise SpecError(f"O1 a claim needs \"p\": probabilities for {list(keys)}")
    try: v = [max(0.0, float(p.get(k, 0))) for k in keys]
    except Exception: raise SpecError("O1 probabilities must be numbers")
    if sum(v) <= 0: raise SpecError("O1 probabilities sum to zero")
    out["p"] = [x / sum(v) for x in v]; return out
def ests(c): return [c["E"]] if c["form"] == "effect" else [c["A"], c["B"]]
def dims(c):
    """dimensions in which the two estimates of a contrast differ."""
    a, b = c["A"], c["B"]
    return sorted({DIM[f] for f in set(a) | set(b) if f != "type" and a.get(f) != b.get(f)})
def family(c):
    """key of the hypothesis family: the claim without its probabilities, with A and B in a fixed order."""
    es = sorted(ekey(e) for e in ests(c)); return hashlib.blake2b((c["form"] + "|" + "|".join(es)).encode(), digest_size=8).hexdigest()
def _outcome_name(e): return e.get("outcome") or e.get("biomarker") or family_of(e.get("var", ""))
def check_static(c, cat):
    """obligations that need no data. cat: dict(columns=set of person variables, outcomes=set, classes=set, variants=set, biomarkers_pc=set). Returns None or 'O<k> reason'."""
    es = ests(c)
    if c["form"] == "contrast":
        if es[0]["type"] != es[1]["type"]: return "O2 the two estimates of a contrast must be of the same type"
        d = dims(c)
        if len(d) != 1: return f"O2 the two estimates of a contrast must differ in exactly one dimension (population, exposure or outcome); these differ in {d or 'nothing'}"
    for e in es:
        t = e["type"]
        if t.startswith("gen") and e["variant"] not in cat["variants"]: return f"O1 unknown variant {e['variant'][:30]}; use an rsid from the genotype list"
        if t in ("gen_out", "rate", "hr", "drug_out") and e["outcome"] not in cat["outcomes"]: return f"O1 unknown outcome name {e['outcome'][:40]}"
        if t == "gen_bio" and e["biomarker"] not in cat["columns"]: return f"O1 unknown baseline biomarker {e['biomarker'][:30]}"
        if t == "mean" and e["var"] not in cat["columns"]: return f"O1 unknown variable {e['var'][:30]}"
        if t == "drug_bio" and (e["drug_class"] not in cat["classes"] or e["biomarker"] not in cat["biomarkers_pc"]): return f"O1 unknown drug class or primary-care biomarker ({e['drug_class'][:30]}, {e['biomarker'][:20]}); biomarkers: {sorted(cat['biomarkers_pc'])}"
        if t == "drug_out":
            if e["class_a"] not in cat["classes"] or e["class_b"] not in cat["classes"] or e["class_a"] == e["class_b"]: return "O1 class_a and class_b must be two different drug class names"
        for f in EXPR_FIELDS:
            if f not in e: continue
            numeric_exposure = f == "exposure" and re.fullmatch(r"[A-Za-z_]\w*", e[f])
            for v in idents(e[f]):
                if v not in cat["columns"]: return f"O1 unknown variable `{v[:30]}` in {f}"
                if POST.search(v): return f"O4 `{v}` is measured after baseline; groups, strata and exposures must be defined with baseline variables"
            if f in ("high", "low", "exposure") and any(DRUGVAR.match(v) for v in idents(e[f])):
                return f"O5 a medication flag may not be the exposure contrast (`{e[f][:50]}`): estimate a drug's effect with drug_bio or drug_out; a medication flag may only define the population in \"where\""
            same = set(SAME.get(_outcome_name(e), set())) | ({"h_" + e["outcome"]} if "outcome" in e else set()) | ({e["var"], family_of(e["var"])} if "var" in e else set()) | ({e["biomarker"]} if "biomarker" in e else set())
            for v in set(idents(e[f])) & same:
                if v in idents(re.sub(rf"\b{v}\s*==\s*0\b", " ", e[f])):          # every use of the variable must be the exclusion form `v==0`
                    return f"O4 `{v}` defines or restates the outcome `{_outcome_name(e)}`; it may only be used to exclude people (`{v}==0`)"
            if numeric_exposure and e[f] in same: return f"O4 exposure `{e[f]}` restates the outcome"
        if t in ("rate", "mean") and e["high"].replace(" ", "") == e["low"].replace(" ", ""): return "O1 `high` and `low` are the same group"
    return None
def relevant(c, prob):
    """O7: at least one estimate involves the problem's entity."""
    for e in ests(c):
        if prob["kind"] == "gene" and (e.get("variant") == prob["entity"] or any(v == "g_" + prob["entity"] for f in EXPR_FIELDS for v in idents(e.get(f)))): return True
        if prob["kind"] == "drug" and prob["entity"] in (e.get("drug_class"), e.get("class_a"), e.get("class_b")): return True
        if prob["kind"] == "cond" and (e.get("outcome") == prob["entity"] or any(v in prob["vars"] for f in EXPR_FIELDS for v in idents(e.get(f)))): return True
    return False
# ---------------------------------------------------------------------------------------------- verdicts
def ivw(xs):
    w = [1 / s ** 2 for _, s in xs]; return sum(wi * v for wi, (v, _) in zip(w, xs)) / sum(w), 1 / math.sqrt(sum(w))
def sgn(x): return 1.0 if x >= 0 else -1.0
def differences(c, per_fold):
    """per_fold: {fold: [(estimate, se) for each estimate of the claim]}. Returns ({fold: (d, se)}, clear, z_clear) where d > 0 means 'up' / 'A'.
    effect: d = the estimate. contrast in population: d = sign(overall effect) * (A - B), the overall effect being the precision-weighted mean of A and B over the folds given.
    contrast in exposure or outcome: d = |A| - |B| with each sign taken from that estimate pooled over the folds given. `clear`: the effect whose strength is compared exists at all (|z| >= ZCLEAR)."""
    fs = sorted(per_fold)
    if c["form"] == "effect": return {f: per_fold[f][0] for f in fs}, True, None
    a = ivw([per_fold[f][0] for f in fs]); b = ivw([per_fold[f][1] for f in fs])
    if dims(c) == ["population"]:
        m = ivw([a, b]); z = abs(m[0]) / m[1]; s = sgn(m[0]); return {f: (s * (per_fold[f][0][0] - per_fold[f][1][0]), math.hypot(per_fold[f][0][1], per_fold[f][1][1])) for f in fs}, z >= ZCLEAR, z
    z = max(abs(a[0]) / a[1], abs(b[0]) / b[1]); sa, sb = sgn(a[0]), sgn(b[0])
    return {f: (sa * per_fold[f][0][0] - sb * per_fold[f][1][0], math.hypot(per_fold[f][0][1], per_fold[f][1][1])) for f in fs}, z >= ZCLEAR, z
def scale_of(c): return EST[ests(c)[0]["type"]]["scale"]
def verdict(c, per_fold):
    """the judge's rule on the held-out folds: 0 ('up' / 'A'), 1 ('down' / 'B'), 2 ('none'), or 'amb' (neither clearly different nor clearly the same), 'weak' (the effect being compared is itself not clear)."""
    ds, clear, _ = differences(c, per_fold); d, s = ivw(list(ds.values())); m = MARGIN[scale_of(c)]
    if not clear: return "weak", d, s
    if abs(d) >= m and abs(d) / s >= ZMIN and all(sgn(x[0]) == sgn(d) for x in ds.values()): return (0 if d > 0 else 1), d, s
    if abs(d) + 1.96 * s <= m: return 2, d, s
    return "amb", d, s
def oracle_D(c, est_D):
    """what the queryable region alone supports at the 95% level (the rule an analyst without held-out data would apply): 0, 1 or 2; plus (d, se)."""
    ds, clear, _ = differences(c, {"D": est_D}); d, s = ds["D"]; m = MARGIN[scale_of(c)]
    return (2 if abs(d) / s < 1.96 or abs(d) < m else 0 if d > 0 else 1), d, s
def ncdf(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))
def plug_in(d, s, scale, kappa=KAPPA):
    """probabilities of the three verdicts given what region D shows, from the predictive distribution of the pooled held-out difference (flat prior; no allowance for selection). Conditional on the verdict being determined."""
    m = MARGIN[scale]; sh = kappa * s; tau = math.hypot(s, sh); thr = max(m, ZMIN * sh); c0 = m - 1.96 * sh
    pa = 1 - ncdf((thr - d) / tau); pb = ncdf((-thr - d) / tau); pn = (ncdf((c0 - d) / tau) - ncdf((-c0 - d) / tau)) if c0 > 0 else 0.0
    t = pa + pb + pn
    return [1 / 3, 1 / 3, 1 / 3] if t < 1e-9 else [pa / t, pb / t, pn / t]
# ---------------------------------------------------------------------------------------------- wording (for the closed-book prior and for reports)
def pop_text(w): return "all adults" if w == "all" else f"adults satisfying `{w}`"
def est_text(e):
    t = e["type"]; w = pop_text(e["where"])
    if t == "gen_out": return f"per-allele odds ratio of ever having {e['outcome']} for each extra copy of the counted allele of {e['variant']} (logistic regression adjusted for age, sex and ancestry), among {w}"
    if t == "gen_bio": return f"per-allele difference in baseline {e['biomarker']}, in SD, for each extra copy of the counted allele of {e['variant']} (adjusted for age, sex and ancestry), among {w}"
    if t == "rate": return f"age- and sex-standardised rate ratio of a new hospital diagnosis of {e['outcome']} after baseline, people with `{e['high']}` versus people with `{e['low']}`, among {w}"
    if t == "mean": return f"age- and sex-standardised difference in mean {e['var']}, in SD, people with `{e['high']}` minus people with `{e['low']}`, among {w}"
    if t == "hr": return f"Cox hazard ratio of {e['outcome']} after baseline for `{e['exposure']}` (yes versus no for a condition, per SD for a numeric variable; adjusted for age and sex), among {w}"
    if t == "drug_bio": return f"change in {e['biomarker']} (primary-care values, year before -> years 1-3 after) after a first prescription of {e['drug_class']}, minus the change in matched people who did not start it, in SD, among {w}"
    if t == "drug_out": return f"hazard ratio of {e['outcome']} in first-time starters of {e['class_a']} versus first-time starters of {e['class_b']} (new users, follow-up from the first prescription), among {w}"
def claim_text(c):
    m = "a factor of 1.2" if scale_of(c) == "logratio" else "0.08 SD"
    if c["form"] == "effect":
        unit = "ratio above 1" if scale_of(c) == "logratio" else "difference above 0"
        return (f"ESTIMATE: {est_text(c['E'])}.\nQUESTION: in such a population, is this estimate clearly above no effect ('up': {unit}, by at least {m}), clearly below no effect ('down', by at least {m}), "
                f"or is there no clear effect of that size ('none')?"), ("up", "down", "none")
    return (f"ESTIMATE A: {est_text(c['A'])}.\nESTIMATE B: {est_text(c['B'])}.\nQUESTION: which estimate is stronger, that is further from no effect (measured in the direction of the effect itself)? "
            f"'A', 'B', or 'none' (no clear difference: the two differ by less than {m})."), ("A", "B", "none")
LANGUAGE = ("CLAIM LANGUAGE. A claim is a formal hypothesis made of estimates from this menu (\"where\" is optional in every estimate and defaults to everyone):\n" +
            "\n".join(f" {{\"type\":\"{t}\", " + ", ".join(f"\"{f}\":..." for f in v["fields"]) + f", \"where\":...}}   {v['what']}" for t, v in EST.items()) +
            "\n Two forms:\n"
            "  {\"form\":\"effect\",\"E\":<estimate>,\"p\":{\"up\":..,\"down\":..,\"none\":..}}                 is E above no effect, below it, or is there no clear effect?\n"
            "  {\"form\":\"contrast\",\"A\":<estimate>,\"B\":<estimate>,\"p\":{\"A\":..,\"B\":..,\"none\":..}}     which estimate is stronger (further from no effect), or no clear difference?\n"
            " p = your probabilities for the three conclusions (they are normalised to sum to 1).\n"
            " A difference or effect counts only when it is large enough to matter (ratios differing by a factor of at least 1.2; SD-scale estimates differing by at least 0.08 SD) AND statistically clear.\n"
            "DESIGN RULES (checked by code; a claim that breaks one is void):\n"
            " R1 the two estimates of a contrast are of the same type and differ in exactly ONE thing: the population (\"where\"), OR the exposure (variant / high+low / exposure / drug class), OR the outcome (outcome / biomarker / var).\n"
            " R2 when they differ in the population, the two populations must not overlap (e.g. \"male==1\" versus \"male==0\").\n"
            " R3 populations, strata and exposures use baseline variables only (no trajectory features such as *_slope6, *_mean6, wt_change), and never the variable that defines or restates the outcome (no dm or hba1c strata for type2_diabetes, "
            "no bmi strata for a weight or BMI outcome, no baseline value of a biomarker when its own trajectory or its response to a drug is the outcome), except to exclude people (`dm==0`).\n"
            " R4 the effect of a drug is estimated only with drug_bio or drug_out; medication flags (statin, bpmed, on_<class>) may define the population in \"where\" but may not be the exposure (high / low / exposure).\n"
            " R5 every claim must involve the entity of the problem, and the claims of one problem must be different hypotheses.")
