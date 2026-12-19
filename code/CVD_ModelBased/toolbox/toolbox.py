"""RWE toolbox v0 (UK Biobank, 2026-11-17): population-level tools an agent can call on real individual-level data.
Every tool takes a population (`where`: pandas-query string over the person table) and returns AGGREGATES only (cells < MIN_N suppressed).

  cohort            who is in a population: size, baseline table, how many have longitudinal series
  stat              count / proportion / Kaplan-Meier cumulative incidence / mean / ratio (the qbank engine)
  match_to_profile  reweight a population to a target baseline table (entropy balancing), e.g. a trial's Table 1, then read outcomes
  compare_matched   compare two populations after coarsened exact matching on chosen covariates
  centiles          cohort-wide centile curves of a biomarker by age (full-cohort trajectory reference)
  centile_position  where a sub-population sits on those curves, and how its members drift across centiles over time
  slopes            individual longitudinal slopes: distribution, reliability, share of fast progressors, differences between groups, later outcomes
  subtypes          trajectory subtyping (k-means on the gridded trajectory): sizes, mean curves, enrichment, later outcomes, stability
  comorbidity       standardised comorbidity profile of a population against a reference, pairwise co-occurrence, new diagnoses
  locus_scan        association of a phenotype with every variant at chosen gene loci WITHIN a population (and, optionally, against a second population)

Time axes for longitudinal tools: "baseline" (years from the assessment visit), "age", or "rx:<class>" (years from the first prescription of a class:
statin, glucose, metformin, bp, raas, insulin). Biomarker families: hba1c (mmol/mol), ldl, hdl, tc, tg, glucose (mmol/L), egfr, sbp, dbp, weight, bmi."""
import numpy as np, pandas as pd, os, sys, subprocess, glob, re, json, warnings
from scipy import optimize, stats
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qbank")); import engine as EN
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import disclosure as DG; from disclosure import Cn, Pc, St, Qt, Ci, Rt, Lb, Refused, reg   # nothing leaves a tool except through these (see disclosure.py)
T = os.environ.get("TB_DIR", "/path/to/cohort_tables/ukb_cvd/tb/"); T = T if T.endswith("/") else T + "/"; VCF = "/path/to/genotypes/"
MIN_N = DG.MIN_N                                # smallest group that may be described (TB_MIN_N: 10 on UK Biobank, 21 on All of Us); the release rules live in disclosure.py
MIN_EV = max(20, MIN_N); EN.MIN_N = MIN_N; EN.MASK = DG.mask; EN.VAR = DG.var; EN.COUNT = DG.rc; EN.QUANT = (lambda p, n: min(1.0, max(0.0, round(p / (DG.ROUND / n)) * (DG.ROUND / n)))) if DG.ROUND > 1 else None     # smallest number of events for a model or a rate ratio
_C = {}
FOLD = os.environ.get("TB_FOLD", "ALL"); FOLDS = {"D": ["D"], "H": ["H1", "H2"], "H1": ["H1"], "H2": ["H2"]}
def _restrict(df):
    """keep only the participants of the active regional fold (TB_FOLD = D | H | H1 | H2; ALL = everyone)."""
    if FOLD == "ALL": return df
    if "fe" not in _C:
        f = pd.read_parquet(T + "folds.parquet"); _C["fe"] = set(f[f.fold.isin(FOLDS[FOLD])].eid.values)
    return df[df.eid.isin(_C["fe"])].reset_index(drop=True)
def person():
    if "p" not in _C:
        B = pd.read_parquet(T + "person.parquet"); t = np.fmin(np.where(B.E_mace == 1, B.T_mace, np.nan), np.where(B.E_revasc == 1, B.T_revasc, np.nan)); e = np.isfinite(t)
        B["T_mace4"] = np.where(e, t, B.T_mace); B["E_mace4"] = e.astype(int)   # MACE or coronary revascularisation ("expanded MACE")
        _C["p"] = _restrict(B); DG.VOCAB.update(B.columns); DG.VOCAB.update(c[2:] for c in B.columns if c[:2] in ("c_", "g_"))
    return _C["p"]
FAMS = {os.path.basename(f)[5:-8] for f in glob.glob(T + "labs_*.parquet")}
def labs(f):
    if f not in FAMS: raise Refused("unknown biomarker family; available: " + ", ".join(sorted(FAMS)))
    if f not in _C: _C[f] = _restrict(pd.read_parquet(T + f"labs_{f}.parquet"))
    return _C[f]
def rxidx():
    if "rx" not in _C: _C["rx"] = _restrict(pd.read_parquet(T + "rxidx.parquet"))
    return _C["rx"]
def _pop(where): B = person(); return B if where in (None, "", "all") else B[DG.mask(B, where)]     # populations are written in the closed expression language, never passed to a query engine
_ev = DG.mask; _val = DG.value
def _r(x, k=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)): return None
    return round(float(x), k)
def _share(mask): return Pc(int(np.asarray(mask).sum()), len(mask))
def _ranked(family, ref="all", bin_years=5, period=2):
    """every measurement expressed as its percentile among the reference population's values of the same sex, age band and calendar period
    (reference distribution = one mean per person per stratum). Removes assay changes and shifts in who gets tested, as far as they affect the reference alike."""
    key = ("rank", family, ref)
    if key not in _C:
        L = labs(family).merge(person()[["eid", "male"]], on="eid"); L = L.assign(st=(L.age_at // bin_years).astype(int) * 10000 + ((1970 + L.day / 365.25) // period).astype(int) * 2 + L.male)
        R = L[L.eid.isin(_pop(ref).eid.values)].groupby(["st", "eid"]).value.mean().reset_index(); rank = np.full(len(L), np.nan); refs = {k: np.sort(g.value.values) for k, g in R.groupby("st") if len(g) >= 100}
        for k, ix in L.groupby("st").indices.items():
            if k in refs: v = refs[k]; x = L.value.values[ix]; rank[ix] = 100 * (np.searchsorted(v, x, "left") + np.searchsorted(v, x, "right")) / 2 / len(v)
        _C[key] = L.assign(value=rank).dropna(subset=["value"])[["eid", "day", "value", "age_at", "yr0"]]
    return _C[key]
def calendar_drift(family, age_range=(60, 65)):
    """median of the biomarker among people of a fixed age band, by calendar period: shows assay / testing-practice drift that contaminates raw trajectories."""
    L = labs(family); x = L[(L.age_at >= age_range[0]) & (L.age_at < age_range[1])]; x = x.assign(y=((1970 + x.day / 365.25) // 2 * 2).astype(int)); g = x.groupby("y").agg(size=("value", "size"), median=("value", "median"), people=("eid", "nunique"))
    return dict(tool="calendar_drift", family=family, age_range=list(age_range), median_by_period={Lb(int(k)): Qt(r["median"], 0.5, r["people"], 2) for k, r in g[g["size"] >= 2000].iterrows()})
def _series(family, pop, axis, relative_ref=None):
    """longitudinal measurements of the population with a time variable `x` on the requested axis. relative_ref: use percentile ranks against that reference population."""
    L = labs(family) if relative_ref is None else _ranked(family, relative_ref); L = L[L.eid.isin(pop.eid.values)]
    if axis == "baseline": return L.assign(x=L.yr0)
    if axis == "age": return L.assign(x=L.age_at)
    if axis.startswith("rx:"):
        r = rxidx(); r = r[r.cls == axis[3:]][["eid", "idx"]]; L = L.merge(r, on="eid"); return L.assign(x=(L.day - L.idx) / 365.25)
    raise ValueError("axis must be baseline, age or rx:<class>")
def _km(t, e, at, w=None):
    t = np.asarray(t, float); e = np.asarray(e, int); ok = np.isfinite(t); t, e = t[ok], e[ok]; w = np.ones(len(t)) if w is None else np.asarray(w, float)[ok]
    o = np.argsort(t); t, e, w = t[o], e[o], w[o]; risk = np.cumsum(w[::-1])[::-1]; m = (e == 1) & (t <= at)
    return float(1 - np.prod(1 - w[m] / risk[m])) if m.any() else 0.0
def _cuminc(d, oc, t, pre="", w=None):
    tt = d[pre + "T_" + oc].values; ee = d[pre + "E_" + oc].values; ok = np.isfinite(tt); k = int(((ee == 1) & ok & (tt <= t)).sum())
    if ok.sum() < MIN_N or k < MIN_N: return None
    return Ci(_km(tt, ee, t, None if w is None else np.asarray(w)), int(ok.sum()), k)

# ------------------------------------------------------------------ 1. cohort
NUM = ["age", "bmi", "sbp", "ldl", "hdl", "tg", "hba1c", "egfr", "crp", "lpa", "n_comorb", "n_drugs"]
BIN = ["male", "cur", "dm", "ascvd", "mi", "stroke", "hf", "af", "ckd", "cancer", "statin", "bpmed", "gp"]
def cohort(where="all"):
    d = _pop(where); n = reg(d.eid.values, where); out = dict(tool="cohort", where=where, n=Cn(n))
    if n < MIN_N: return out
    num = {v: pd.to_numeric(d[v], errors="coerce") for v in NUM}; out["mean"] = {v: St(x.mean(), int(x.notna().sum()), 2) for v, x in num.items()}; out["percent"] = {v: _share(d[v] == 1) for v in BIN}
    out["with_3plus_measurements"] = {f: Cn(int(((labs(f)[labs(f).eid.isin(d.eid.values)].groupby("eid").size()) >= 3).sum())) for f in ("hba1c", "ldl", "egfr", "sbp", "weight")}
    return out
def stat(node, frame="person"):
    v, info, err = EN.safe(person(), node); ns = [c["n"] for c in info if "n" in c]; nmin = min(ns) if ns else 0
    val = Lb(v) if isinstance(v, str) else None if v is None else (Cn(int(v)) if isinstance(node, dict) and node.get("op") == "count" else St(v, nmin, 3))
    return dict(tool="stat", value=val, cells=[{k: Cn(c[k]) for k in c if k in ("n", "events")} for c in info], error=Lb(err) if err else None)

# ------------------------------------------------------------------ 2. matching
def _ebal(X, target):
    """entropy-balancing weights: minimise sum w log w subject to weighted means of X = target."""
    sd = X.std(0); sd[sd == 0] = 1; Z = (X - target) / sd
    f = lambda lam: np.log(np.exp(Z @ lam - (Z @ lam).max()).sum()) + (Z @ lam).max()
    g = lambda lam: (lambda w: (w[:, None] * Z).sum(0))(np.exp(Z @ lam - (Z @ lam).max()) / np.exp(Z @ lam - (Z @ lam).max()).sum())
    r = optimize.minimize(f, np.zeros(X.shape[1]), jac=g, method="BFGS", options=dict(maxiter=500)); e = Z @ r.x; w = np.exp(e - e.max()); return w / w.sum(), bool(r.success)
def match_to_profile(where, targets, outcomes=(("mace", 5),), pre=""):
    """targets: {variable: target mean (binary variables: proportion 0-1)}. Returns achieved means, effective sample size and outcomes before/after weighting."""
    if pre not in ("", "L6_"): raise Refused("pre must be '' or 'L6_'")
    d = _pop(where); v = list(targets); [DG.var(k) for k in v]; d = d.dropna(subset=v); n = reg(d.eid.values, where)
    if n < 50: return dict(tool="match_to_profile", error="population too small after dropping missing matching variables", n=Cn(n))
    X = d[v].values.astype(float); tg = np.array([targets[k] for k in v], float); w, ok = _ebal(X, tg); ess = 1 / (w ** 2).sum(); ne = int(ess)
    if ne < max(MIN_N, 20): return dict(tool="match_to_profile", where=where, n=Cn(n), error="the targets cannot be matched with enough people (effective sample size too small)")   # also keeps the extremes of a variable from being probed by moving a target
    out = dict(tool="match_to_profile", where=where, n=Cn(n), effective_n=St(ess, n, 0), converged=bool(ok), means_before={k: St(X[:, i].mean(), n, 3) for i, k in enumerate(v)}, means_after={k: St((w * X[:, i]).sum(), ne, 3) for i, k in enumerate(v)}, targets=targets, outcomes=[])
    for oc, t in outcomes: out["outcomes"].append(dict(outcome=oc, t=Lb(t), unweighted_pct=_cuminc(d, oc, t, pre), weighted_pct=_cuminc(d, oc, t, pre, w * n)))
    return out
def _cem_weights(a, b, match_on):
    def key(df):
        ks = []
        for m in match_on:
            x = pd.to_numeric(df[m], errors="coerce")
            if m == "age": ks.append((x // 5).astype("Int64").astype(str))
            elif x.dropna().nunique() <= 5: ks.append(x.astype("Int64").astype(str))
            else:
                q = pd.concat([pd.to_numeric(a[m], errors="coerce"), pd.to_numeric(b[m], errors="coerce")]).quantile([.2, .4, .6, .8]).values; ks.append(pd.Series(np.searchsorted(q, x.values), index=df.index).where(x.notna(), -1).astype(str))
        return ks[0].str.cat(ks[1:], sep="|") if len(ks) > 1 else ks[0]
    ka, kb = key(a), key(b); pa = ka.value_counts(normalize=True); pb = kb.value_counts(normalize=True); common = pa.index.intersection(pb.index)
    wa = ka.isin(common).astype(float).values; wb = kb.map((pa[common] / pb[common])).fillna(0).values; return wa, wb
def compare_matched(where_a, where_b, match_on, what):
    """what: {"type":"cuminc","outcome":..,"t":..,"pre":""} | {"type":"mean","var":..} | {"type":"slope","family":..,"axis":"baseline","window":[0,6]}"""
    a, b = _pop(where_a).copy(), _pop(where_b).copy(); [DG.var(m) for m in match_on]
    if what["type"] == "mean": DG.var(what["var"])
    if what.get("pre", "") not in ("", "L6_"): raise Refused("pre must be '' or 'L6_'")
    if what["type"] == "slope":
        for d in (a, b): s = _slope_table(what["family"], d, what.get("axis", "baseline"), what.get("window", [0, 6])); d["_y"] = d.eid.map(s.slope)
        a, b = a.dropna(subset=["_y"]), b.dropna(subset=["_y"])
    a, b = a.dropna(subset=match_on), b.dropna(subset=match_on)
    if len(a) < 30 or len(b) < 30: return dict(tool="compare_matched", error="too few people with the needed data", n_a=Cn(len(a)), n_b=Cn(len(b)))
    wa, wb = _cem_weights(a, b, match_on); na = reg(a.eid.values[wa > 0], where_a, where_b); nb = reg(b.eid.values[wb > 0], where_b, where_a); eb = int(wb.sum() ** 2 / (wb ** 2).sum()) if nb else 0
    if min(na, nb, eb) < MIN_N: return dict(tool="compare_matched", error="too few people left after matching")
    def val(d, w):
        if what["type"] == "cuminc":
            tt = d[what.get("pre", "") + "T_" + what["outcome"]].values; ee = d[what.get("pre", "") + "E_" + what["outcome"]].values
            if ((ee == 1) & np.isfinite(tt) & (tt <= what["t"]) & (w > 0)).sum() < MIN_N: return None
            return 100 * _km(tt, ee, what["t"], w)
        y = pd.to_numeric(d[what["var"]] if what["type"] == "mean" else d["_y"], errors="coerce").values; ok = np.isfinite(y) & (w > 0); return float((w[ok] * y[ok]).sum() / w[ok].sum()) if ok.sum() >= MIN_N else None
    va, vb, vb0 = val(a, wa), val(b, wb), val(b, np.ones(len(b))); rng = np.random.default_rng(0); bs = []
    for _ in range(60):
        ia, ib = rng.integers(0, len(a), len(a)), rng.integers(0, len(b), len(b)); x, y = val(a.iloc[ia], wa[ia]), val(b.iloc[ib], wb[ib])
        if x is not None and y is not None: bs.append(x - y)
    nn = min(na, eb)
    return dict(tool="compare_matched", n_a=Cn(na), n_b=Cn(nb), effective_n_b=St(eb, nb, 0), matched_on=match_on, value_a=St(va, na), value_b_matched=St(vb, eb), value_b_unmatched=St(vb0, len(b)),
                difference_a_minus_b=St(None if va is None or vb is None else va - vb, nn), ci95=[St(np.percentile(bs, 2.5), nn), St(np.percentile(bs, 97.5), nn)] if len(bs) >= 40 else None)

# ------------------------------------------------------------------ 3. centiles
def _person_bins(family, pop, bin_years):
    L = _series(family, pop, "age"); L = L.assign(ab=(L.x // bin_years) * bin_years); return L.groupby(["eid", "ab"], as_index=False).value.mean()
def centiles(family, where="all", bin_years=5, age_range=(40, 80), sex=None):
    if sex not in (None, 0, 1): raise Refused("sex must be 0, 1 or omitted")
    sx = None if sex is None else f"male=={sex}"; d = _pop(where if sex is None else (sx if where in (None, "", "all") else f"({where}) & {sx}")); reg(d.eid.values, where, sx); pb = _person_bins(family, d, bin_years); pb = pb[(pb.ab >= age_range[0]) & (pb.ab < age_range[1])]; rows = []
    for ab, g in pb.groupby("ab"):
        if len(g) >= 50: row = dict(age_from=Lb(int(ab)), n=Cn(len(g))); row.update({Lb(f"p{q}"): Qt(g.value.quantile(q / 100), q / 100, len(g), 2) for q in (5, 25, 50, 75, 95)}); rows.append(row)
    return dict(tool="centiles", family=family, where=where, sex=sex, note="one value per person per age bin (person mean); primary-care testing is indication-driven, so curves describe people who were tested", table=rows)
def centile_position(family, where, ref="all", bin_years=5):
    """percentile of each measurement of `where` among the reference population of the same sex, age band and calendar period; then the drift of that percentile within people."""
    L = _ranked(family, ref, bin_years); L = L[L.eid.isin(_pop(where).eid.values)]; L = L.assign(ab=(L.age_at // bin_years) * bin_years); s = L.groupby(["eid", "ab"], as_index=False).value.mean(); npp = reg(s.eid.unique(), where, ref)
    out = dict(tool="centile_position", family=family, where=where, ref=ref, n_people=Cn(npp), by_age=[])
    if npp < MIN_N: return out
    for ab, g in s.groupby("ab"):
        if len(g) >= 30: out["by_age"].append(dict(age_from=Lb(int(ab)), n=Cn(len(g)), median_percentile=Qt(g.value.median(), 0.5, len(g), 1), pct_above_p90=_share(g.value >= 90), pct_below_p10=_share(g.value <= 10)))
    out["median_percentile_overall"] = Qt(s.value.median(), 0.5, npp, 1); s = s.sort_values(["eid", "ab"]); f, l = s.groupby("eid").first(), s.groupby("eid").last(); k = l.ab - f.ab; ds = ((l.value - f.value) / k * 10)[k >= 2 * bin_years]
    if len(ds) >= 30: out["within_person_drift"] = dict(n=Cn(len(ds)), mean_percentile_points_per_decade=St(ds.mean(), len(ds), 2), pct_rising_10plus_per_decade=_share(ds >= 10), pct_falling_10plus_per_decade=_share(ds <= -10))
    return out

# ------------------------------------------------------------------ 4. slopes
def _slope_table(family, pop, axis="baseline", window=(0, 6), min_n=3, min_span=2, relative_ref=None):
    L = _series(family, pop, axis, relative_ref); L = L[(L.x >= window[0]) & (L.x <= window[1])]
    if len(L) == 0: return pd.DataFrame(columns=["slope", "se2", "n", "level"])
    g = L.groupby("eid"); n = g.x.size(); sx, sy = g.x.sum(), g.value.sum(); sxx = (L.x ** 2).groupby(L.eid).sum(); sxy = (L.x * L.value).groupby(L.eid).sum(); syy = (L.value ** 2).groupby(L.eid).sum()
    den = n * sxx - sx ** 2; slope = (n * sxy - sx * sy) / den; ic = (sy - slope * sx) / n; sse = (syy - ic * sy - slope * sxy).clip(lower=0); se2 = sse / (n - 2).clip(lower=1) * n / den
    ok = (n >= min_n) & ((g.x.max() - g.x.min()) >= min_span) & (den > 0); return pd.DataFrame({"slope": slope, "se2": se2, "n": n, "level": sy / n})[ok]
def slopes(family, where="all", axis="baseline", window=(0, 6), by=None, below=None, above=None, outcome=None, relative_ref=None):
    """by: {label: where}; below/above: thresholds for the share of fast changers; outcome: {"outcome":"mace","t":6} read from the end of the window (baseline axis only)."""
    d = _pop(where); s = _slope_table(family, d, axis, window, relative_ref=relative_ref); n = reg(s.index.values, where)
    if n < 30: return dict(tool="slopes", error="fewer than 30 people with >=3 measurements spanning >=2 years in the window", n=Cn(n))
    v = s.slope.var(); noise = s.se2.mean(); out = dict(tool="slopes", family=family, where=where, axis=axis, window=list(window), n=Cn(n), mean=St(s.slope.mean(), n), sd=St(s.slope.std(), n), p10=Qt(s.slope.quantile(.1), .1, n), median=Qt(s.slope.median(), .5, n), p90=Qt(s.slope.quantile(.9), .9, n),
                                                 reliability=St(max(0.0, 1 - noise / v), n), sd_true_estimate=St(np.sqrt(max(v - noise, 0)), n), mean_measurements=St(s.n.mean(), n, 1), unit=Lb(("percentile points per year relative to '" + relative_ref + "' of the same age, sex and calendar period") if relative_ref else "biomarker units per year (raw values: check calendar_drift before reading the absolute level of the slope)"))
    if below is not None: out[Lb(f"pct_below_{below}")] = _share(s.slope < below)
    if above is not None: out[Lb(f"pct_above_{above}")] = _share(s.slope > above)
    d = d.set_index("eid").join(s, how="inner")
    if by:
        import statsmodels.api as sm; out["by"] = []
        for lab, w in by.items():
            m = _ev(d, w); k = int(m.sum())
            if k < 30 or n - k < 30: out["by"].append(dict(group=lab, n=Cn(k), note="too few")); continue
            reg(d.index.values[m], where, w); X = sm.add_constant(pd.DataFrame({"g": m.astype(float), "age": d.age.values, "male": d.male.values}, index=d.index).astype(float)); ok = X.notna().all(1); r = sm.OLS(d.slope[ok], X[ok]).fit(); pr = [k, n - k]
            item = dict(group=lab, n=Cn(k), mean_slope=St(d.slope[m].mean(), k), mean_slope_others=St(d.slope[~m].mean(), n - k), adjusted_difference=St(r.params["g"], n, parts=pr), ci95=[St(r.conf_int().loc["g", 0], n, parts=pr), St(r.conf_int().loc["g", 1], n, parts=pr)])
            if below is not None: item[Lb(f"pct_below_{below}")] = _share(d.slope[m] < below)
            out["by"].append(item)
    if outcome and axis == "baseline":
        oc, t = outcome["outcome"], outcome["t"]; lo, hi = s.slope.quantile([1 / 3, 2 / 3]); res = []
        for lab, m in (("lowest third of slope", d.slope <= lo), ("middle third", (d.slope > lo) & (d.slope <= hi)), ("highest third of slope", d.slope > hi)):
            g = d[m]; tt = g["T_" + oc].values - window[1]; ee = g["E_" + oc].values; ok = tt > 0; k = int(((ee == 1) & ok & (tt <= t)).sum())
            res.append(dict(group=lab, n=Cn(int(ok.sum())), cuminc_pct=Ci(_km(tt[ok], ee[ok], t), int(ok.sum()), k) if k >= MIN_N else None))
        out["outcome_after_window"] = dict(outcome=oc, years=Lb(t), groups=res)
    return out

# ------------------------------------------------------------------ 5. trajectory subtypes
FEATS = {"age >=65": "age>=65", "men": "male==1", "diabetes": "dm==1", "ASCVD": "ascvd==1", "eGFR <60": "egfr<60", "current smoker": "cur==1", "BMI >=30": "bmi>=30", "hs-CRP >=2": "crp>=2", "Lp(a) >=125": "lpa>=125",
         "top-third coronary polygenic score": "prs_top==1", "2+ chronic conditions": "n_comorb>=2", "depression": "c_depression==1", "COPD": "c_copd==1", "10+ drugs": "n_drugs>=10", "heart failure": "hf==1", "atrial fibrillation": "af==1"}
def _grid(family, pop, axis, grid, min_bins, center, relative_ref=None):
    L = _series(family, pop, axis, relative_ref); L = L[(L.x >= grid[0]) & (L.x < grid[-1])]; L = L.assign(b=np.searchsorted(grid, L.x.values, side="right") - 1)
    M = L.groupby(["eid", "b"]).value.mean().unstack("b").reindex(columns=range(len(grid) - 1)); M = M[M.notna().sum(1) >= min_bins]
    if center: M = M[M[0].notna()]
    M = M.interpolate(axis=1, limit_direction="both"); return M
def subtypes(family, where="all", axis="baseline", grid=(0, 1, 2, 3, 4, 5, 6), k=4, center=False, min_bins=None, features=None, outcomes=(("mace", 6), ("death", 6)), seed=0, return_labels=False, relative_ref=None):
    """k-means on each person's gridded trajectory (bin means, linear interpolation). center=True clusters the change from the first bin (shape, not level)."""
    from sklearn.cluster import KMeans; from sklearn.metrics import adjusted_rand_score
    d = _pop(where); M = _grid(family, d, axis, list(grid), min_bins or max(3, len(grid) - 3), center, relative_ref); n = len(M)
    if n < 200: return dict(tool="subtypes", error="fewer than 200 people with enough measurements", n=Cn(n))
    reg(M.index.values, where); V = M.values - (M.values[:, [0]] if center else 0); V = V / np.nanstd(M.values)
    km = KMeans(k, n_init=10, random_state=seed).fit(V); lab = km.labels_; order = np.argsort([M.values[lab == j][:, -1].mean() for j in range(k)]); remap = {int(j): i for i, j in enumerate(order)}; lab = np.array([remap[int(x)] for x in lab])
    rng = np.random.default_rng(seed); ari = []
    for _ in range(5):
        i = rng.integers(0, n, n); k2 = KMeans(k, n_init=5, random_state=int(rng.integers(1e6))).fit(V[i]); ari.append(adjusted_rand_score(lab, k2.predict(V)))
    Pf = d.set_index("eid").reindex(M.index); feats = features or FEATS; out = dict(tool="subtypes", family=family, where=where, axis=axis, grid=list(grid), centered=bool(center), values=Lb("percentile vs " + relative_ref if relative_ref else "raw"), k=k, n=Cn(n), stability_ari=St(np.mean(ari), n, 2), clusters=[])
    base_share = {f: _ev(Pf, e).mean() for f, e in feats.items()}; hi = grid[-1]
    for j in range(k):
        m = lab == j; g = Pf[m]; nj = int(m.sum()); c = dict(subtype=Lb(j), n=Cn(nj))
        if nj < MIN_N: out["clusters"].append(c); continue
        fm = {f: _ev(g, e) for f, e in feats.items()}
        c["share_pct"] = Pc(nj, n, 1); c["mean_curve"] = [St(x, nj, 2) for x in M.values[m].mean(0)]
        c["enrichment_ratio"] = {f: (St(DG.rc(int(fm[f].sum())) / nj / base_share[f], nj, 2) if base_share[f] > 0 and fm[f].sum() >= MIN_N else None) for f in feats}
        c["percent"] = {f: _share(fm[f]) for f in feats}
        oc_rows = []
        for oc, t in outcomes:
            if axis == "baseline": tt = g["T_" + oc].values - hi; ok = tt > 0
            elif axis.startswith("rx:"):
                idx = g.index.map(rxidx()[rxidx().cls == axis[3:]].set_index("eid").idx); tl = (idx + hi * 365.25 - g.day_0.values) / 365.25; tt = g["T_" + oc].values - tl; ok = (tt > 0) & (idx.values >= g.day_0.values)
            else: continue
            ee = g["E_" + oc].values; kk = int(((ee == 1) & ok & (tt <= t)).sum()); oc_rows.append(dict(outcome=oc, years_after_window=Lb(t), n=Cn(int(ok.sum())), cuminc_pct=Ci(_km(tt[ok], ee[ok], t), int(ok.sum()), kk) if kk >= MIN_N else None))
        c["outcomes"] = oc_rows; out["clusters"].append(c)
    if return_labels: return out, pd.Series(lab, index=M.index)
    return out

# ------------------------------------------------------------------ 6. comorbidity
COND = None
def _conds():
    global COND
    if COND is None: COND = [c for c in person().columns if c.startswith("c_")] + ["dm", "hf", "af", "ckd", "ascvd"]
    return COND
def comorbidity(where, ref="all", top=12, pairs=8):
    """prevalence in the population vs the prevalence expected from the reference population with the same age (5-year bands) and sex; pairwise co-occurrence lift."""
    d = _pop(where).copy(); r = _pop(ref).copy(); n = reg(d.eid.values, where)
    if n < 50: return dict(tool="comorbidity", error="population too small", n=Cn(n))
    for x in (d, r): x["_s"] = (x.age // 5).astype(int).astype(str) + "_" + x.male.astype(str)
    cs = _conds(); refprev = r.groupby("_s")[cs].mean(); cnt = d["_s"].value_counts(); exp = (refprev.reindex(cnt.index).fillna(0).mul(cnt, axis=0)).sum() / n; rows = []
    for c in cs:
        k = int(d[c].sum())
        if k < MIN_N: continue
        rows.append(dict(condition=c.replace("c_", ""), observed_pct=Pc(k, n), expected_pct=St(100 * exp[c], n, 2), ratio=St((DG.rc(k) / n) / exp[c], n, 2) if exp[c] > 0 else None))
    rows = sorted(rows, key=lambda x: -(x["ratio"] or 0)); out = dict(tool="comorbidity", where=where, ref=ref, n=Cn(n), standardised_for="age (5-year bands) and sex", most_over_represented=rows[:top], least=rows[-4:],
                                                                    n_conditions_distribution_pct={k: _share(m) for k, m in (("0", d.n_comorb == 0), ("1", d.n_comorb == 1), ("2", d.n_comorb == 2), ("3+", d.n_comorb >= 3))})
    common = sorted(rows, key=lambda x: -(x["observed_pct"] or 0))[:pairs]; pr = []
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            a = "c_" + common[i]["condition"] if "c_" + common[i]["condition"] in d else common[i]["condition"]; b = "c_" + common[j]["condition"] if "c_" + common[j]["condition"] in d else common[j]["condition"]
            k = int(((d[a] == 1) & (d[b] == 1)).sum())
            if k >= MIN_N: pr.append(dict(pair=Lb(f"{common[i]['condition']} + {common[j]['condition']}"), both_pct=Pc(k, n), lift=St((DG.rc(k) / n) / (d[a].mean() * d[b].mean()), n, 2)))
    out["pairs_by_lift"] = sorted(pr, key=lambda x: -(x["lift"] or 0))[:10]
    out["new_diagnoses_10y_pct"] = {o: _cuminc(d, o, 10) for o in ("dementia", "depression", "copd", "ckd", "t2d", "cancer", "vte", "gout") if "T_" + o in d}
    return out

# ------------------------------------------------------------------ 7. locus scan
def _samples():
    if "smp" not in _C:
        f = sorted(glob.glob(VCF + "PCSK9*.vcf.gz"))[0]; s = subprocess.run(["bcftools", "query", "-l", f], capture_output=True, text=True).stdout.split(); _C["smp"] = np.array([int(x.split("_")[0]) for x in s])
    return _C["smp"]
def _phenotype(ph, d):
    t = ph["type"]
    if t == "var":
        DG.var(ph["name"]); y = pd.to_numeric(d.set_index("eid")[ph["name"]], errors="coerce"); return np.log(y.clip(lower=1e-3)) if ph.get("log") else y
    if t == "binary": return pd.Series(_ev(d, ph["expr"]).astype(float), index=d.eid.values)
    if t == "slope": return _slope_table(ph["family"], d, ph.get("axis", "baseline"), ph.get("window", [0, 6])).slope
    if t == "response":   # change of a biomarker after starting a drug class: last value in the year before vs mean of values 60-365 days after
        L = _series(ph["family"], d, "rx:" + ph["cls"]); b = L[(L.x >= -1) & (L.x < 0)].sort_values("x").groupby("eid").value.last(); p = L[(L.x >= 60 / 365.25) & (L.x <= 1)].groupby("eid").value.mean()
        j = pd.concat([b.rename("b"), p.rename("p")], axis=1).dropna(); return (100 * (j.b - j.p) / j.b) if ph.get("metric", "pct_fall") == "pct_fall" else (j.b - j.p)
    if t == "subtype": _, lab = subtypes(ph["family"], ph.get("where", "all"), ph.get("axis", "baseline"), tuple(ph.get("grid", (0, 1, 2, 3, 4, 5, 6))), ph.get("k", 4), ph.get("center", False), return_labels=True); return (lab == ph["subtype"]).astype(float)
    raise ValueError(t)
def locus_scan(phenotype, where="all", genes=("LPA", "APOE", "PCSK9"), compare_where=None, top=8, min_maf=0.01, report_rsids=None):
    """Linear association of the phenotype (residualised on age, sex and 10 ancestry components, then standardised) with ALT-allele dosage at every variant of the listed gene loci,
    inside the population `where`. With compare_where the same scan is run in a second population and the difference of effects is tested for the lead variants."""
    import statsmodels.api as sm
    smp = _samples(); pos = pd.Series(np.arange(len(smp)), index=smp); res = {}; pops = {"main": where} | ({"compare": compare_where} if compare_where else {})
    if any(not re.fullmatch(r"[A-Za-z0-9]+", str(g)) for g in genes): raise Refused("gene names may hold letters and digits only")
    Y = {}
    for nm, w in pops.items():
        d = _pop(w); y = _phenotype(phenotype, d).dropna(); cov = d.set_index("eid")[["age", "male"] + [f"pc{i}" for i in range(1, 11)]].reindex(y.index); ok = cov.notna().all(1) & y.index.isin(pos.index); y, cov = y[ok], cov[ok]
        if len(y) < 500: return dict(tool="locus_scan", error=Lb(f"population '{nm}' has fewer than 500 genotyped people with the phenotype"), n=Cn(len(y)))
        reg(y.index.values, w); r = sm.OLS(y.values.astype(float), sm.add_constant(cov.values.astype(float))).fit().resid; Y[nm] = (pos[y.index].values, (r - r.mean()) / r.std())
    hits = {nm: [] for nm in pops}; ntest = 0
    for gname in genes:
        files = sorted(f for f in glob.glob(VCF + gname + "*.vcf.gz") if re.fullmatch(re.escape(gname) + r"(_part\d+)?\.vcf\.gz", os.path.basename(f)))
        for f in files:
            p = subprocess.Popen(["bcftools", "view", "-H", f], stdout=subprocess.PIPE, bufsize=1 << 24)
            for line in p.stdout:
                i = 0
                for _ in range(9): i = line.index(b"\t", i) + 1
                a = np.frombuffer(line, dtype=np.uint8, offset=i)
                if len(a) != 4 * len(smp): continue
                dos = (a[0::4] == 49).astype(np.float32) + (a[2::4] == 49); hd = line[:i].split(b"\t"); tested = False
                for nm, (ix, y) in Y.items():
                    g = dos[ix]; af = g.mean() / 2
                    if min(af, 1 - af) < min_maf or min(g.sum(), 2 * len(g) - g.sum()) < MIN_N: continue      # fewer than MIN_N copies of the rarer allele among the people analysed: not tested
                    gc = g - g.mean(); vg = (gc ** 2).sum(); b = float((gc * y).sum() / vg); nn = len(y); r2 = b * b * vg / nn; se = float(np.sqrt((1 - r2) / (nn - 2) * nn / vg)); tested = True
                    hits[nm].append((gname, hd[2].decode(), int(hd[1]), hd[3].decode(), hd[4].decode(), af, b, se))
                ntest += tested
    nm_ = len(Y["main"][1]); cols = ["gene", "rsid", "pos", "ref", "alt", "alt_freq", "beta_sd_per_allele", "se"]; out = dict(tool="locus_scan", phenotype=phenotype, where=where, genes=list(genes), n=Cn(nm_), variants_tested=St(ntest, nm_, 0), bonferroni_p=St(0.05 / max(ntest, 1), nm_, sig=3))
    H = pd.DataFrame(hits["main"], columns=cols); H["p"] = 2 * stats.norm.sf((H.beta_sd_per_allele / H.se).abs())
    row = lambda r: dict(gene=Lb(r.gene), rsid=Lb(r.rsid), alt=Lb(r.alt), alt_freq=St(r.alt_freq, nm_), beta_sd_per_allele=St(r.beta_sd_per_allele, nm_), p=St(r.p, nm_, sig=3))       # variant names come from the public reference, not from participants
    lead = H.sort_values("p").groupby("gene").head(1).sort_values("p"); out["lead_variant_per_gene"] = [row(r) for r in lead.head(top).itertuples()]
    if report_rsids: out["requested_variants"] = [row(r) for r in H[H.rsid.isin(report_rsids)].itertuples()]
    if compare_where:
        C = pd.DataFrame(hits["compare"], columns=cols).set_index("rsid"); lead = pd.concat([lead.head(top), H[H.rsid.isin(report_rsids or [])]]).drop_duplicates("rsid"); nc = len(Y["compare"][1]); out["n_compare"] = Cn(nc); out["compare"] = []
        for r in lead.head(top).itertuples():
            if r.rsid in C.index:
                c = C.loc[r.rsid]; z = (r.beta_sd_per_allele - c.beta_sd_per_allele) / np.sqrt(r.se ** 2 + c.se ** 2)
                out["compare"].append(dict(gene=Lb(r.gene), rsid=Lb(r.rsid), beta_main=St(r.beta_sd_per_allele, nm_), beta_compare=St(c.beta_sd_per_allele, nc), p_difference=St(2 * stats.norm.sf(abs(z)), min(nm_, nc), sig=3)))
    return out

TOOLS = {"calendar_drift": calendar_drift, "cohort": cohort, "stat": stat, "match_to_profile": match_to_profile, "compare_matched": compare_matched, "centiles": centiles, "centile_position": centile_position, "slopes": slopes, "subtypes": subtypes, "comorbidity": comorbidity, "locus_scan": locus_scan}
DG.setup(T, person, tag=FOLD); DG.learn(os.path.abspath(__file__), names=FAMS)
DG.install(globals(), TOOLS)          # from here on every public tool is its gated version: there is no ungated entry point
def call(name, args): return DG.call(TOOLS, name, args)
