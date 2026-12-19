"""RWE toolbox v1 = toolbox.py (v0) + survival and longitudinal tools (2026-11-17). Same contract: a population in, aggregates out, cells < 10 suppressed.

Survival      km, cox, competing_risk, rmst, incidence_rate, landmark_cox
Disease flow  disease_after (which diagnoses follow, high vs low stratum), comorbidity_contrast (which diagnoses were already there), disease_order
Drugs         event_study (biomarker around the first prescription / a diagnosis, with matched non-starters), drug_scan (rank drug classes for one biomarker),
              biomarker_scan (rank biomarkers for one drug class), persistence, time_to_target, drug_use
Longitudinal  mixed_model, variability, time_in_range, cumulative_exposure, pre_event, trajectory_classes
Diseases are hospital-record first occurrences (names in DISEASES); "years" always run from the assessment visit unless an index is given."""
from toolbox import *            # noqa
import toolbox as _tb
from toolbox import _pop, _r, _share, _km, _series, _slope_table, _ranked, _ev, _val, _cuminc
T2 = _tb.T
def dx():
    if "dx" not in _tb._C: _tb._C["dx"] = _tb._restrict(pd.read_parquet(T2 + "dx.parquet")).set_index("eid")
    return _tb._C["dx"]
def rxspan():
    if "span" not in _tb._C: _tb._C["span"] = _tb._restrict(pd.read_parquet(T2 + "rxspan.parquet"))
    return _tb._C["span"]
def diseases(): return [c[2:] for c in dx().columns]
PERSON_OC = ("mace", "mace4", "mi", "stroke", "hf", "af", "as", "revasc", "death", "cvdeath", "noncvdeath")
def _event(d, oc, origin=None):
    """years from baseline to the event (NaN if none during follow-up), and a mask of people who already had it at the origin."""
    fu = d.fu.values; o = np.zeros(len(d)) if origin is None else np.asarray(origin, float)
    if oc in PERSON_OC:
        T, E = d["T_" + oc].values, d["E_" + oc].values; te = np.where(E == 1, T, np.nan); prev = ~np.isfinite(T)
    else:
        t = dx()["t_" + oc].reindex(d.eid.values).values.astype(float); te = np.where((t > 0) & (t <= fu), t, np.nan); prev = t <= 0
    prev = prev | (np.isfinite(te) & (te <= o)); return te, prev, fu, o
def _tte(d, oc, origin=None, horizon=None):
    te, prev, fu, o = _event(d, oc, origin); ok = ~prev & (fu > o); E = np.isfinite(te) & ok; Tm = np.where(E, te, fu) - o
    if horizon is not None: E = E & (Tm <= horizon); Tm = np.minimum(Tm, horizon)
    return Tm, E.astype(int), ok
def _km_ci(Tm, E, at):
    o = np.argsort(Tm); t, e = Tm[o], E[o]; n = len(t); risk = n - np.arange(n); m = (e == 1) & (t <= at)
    if not m.any(): return 0.0, 0.0
    s = np.prod(1 - 1.0 / risk[m]); v = s * s * np.sum(1.0 / (risk[m] * np.maximum(risk[m] - 1, 1))); return 1 - s, float(np.sqrt(v))
def _strata(d, origin=None): return ((d.age.values + (0 if origin is None else origin)) // 5).astype(int) * 10 + d.male.values.astype(int)
def _mh(Tm, E, g, s):
    """Mantel-Haenszel rate ratio (group 1 vs 0) over strata, Greenland-Robins variance."""
    a = pd.DataFrame({"T": Tm, "E": E, "g": g, "s": s}).groupby(["s", "g"]).agg(e=("E", "sum"), t=("T", "sum")).unstack("g").fillna(0)
    if ("e", 1) not in a or ("e", 0) not in a: return None
    e1, e0, t1, t0 = a[("e", 1)], a[("e", 0)], a[("t", 1)], a[("t", 0)]; tt = t1 + t0; ok = (t1 > 0) & (t0 > 0); num = (e1 * t0 / tt)[ok].sum(); den = (e0 * t1 / tt)[ok].sum()
    if num <= 0 or den <= 0: return None
    v = ((e1 + e0) * t1 * t0 / tt ** 2)[ok].sum() / (num * den); rr = num / den; se = float(np.sqrt(v)); return rr, se, int(e1.sum()), int(e0.sum()), float(t1.sum()), float(t0.sum())
def _names(x, builtin=()):
    """a list of variable names from a list or a comma-separated text, without repeats and without the ones the tool already includes (two identical columns make a model impossible to fit)."""
    x = [v.strip() for v in x.split(",")] if isinstance(x, str) else list(x or []); alias = {"sex": "male"}; out = []
    for v in x:
        v = alias.get(v, v)
        if v and v not in out and v not in builtin: out.append(v)
    return out
def _groups(d, by):
    if not by: return {"all": np.ones(len(d), bool)}
    return {k: _ev(d, w) for k, w in by.items()}
def _phreg(Tm, E, X):
    from statsmodels.duration.hazard_regression import PHReg
    X = np.asarray(X, float); X = X - X.mean(0); r = PHReg(np.round(np.maximum(Tm, 0.025) / 0.05) * 0.05, X, status=E, ties="efron").fit(disp=0); return r.params, r.bse

# ================================================================== survival
def km(where, outcome, by=None, times=(5, 10)):
    """Kaplan-Meier cumulative incidence (percent, 95% CI) at the listed years; log-rank p when `by` gives two or more groups {label: where}."""
    d = _pop(where); Tm, E, ok = _tte(d, outcome); out = dict(tool="km", outcome=outcome, where=where, groups=[]); G = _groups(d, by); lr_t, lr_e, lr_g = [], [], []
    for i, (lab, m) in enumerate(G.items()):
        mm = m & ok; n, ev = int(mm.sum()), int(E[mm].sum()); row = dict(group=lab, n_at_risk=Cn(n), events=Cn(ev) if ev >= MIN_N else None)
        if n >= MIN_N and ev >= MIN_N:
            reg(d.eid.values[mm], where, (by or {}).get(lab)); prev = 0
            for t in sorted(times):
                k = int((E[mm] & (Tm[mm] <= t)).sum()); p, se = _km_ci(Tm[mm], E[mm], t)
                if k < MIN_N or 0 < k - prev < MIN_N: continue      # each step of a survival curve is a count of events: a time point is shown only with MIN_N events before it and MIN_N since the previous one shown
                row[Lb(f"cuminc_{t}y_pct")] = Ci(p, n, k); row[Lb(f"ci_{t}y")] = [Ci(p - 1.96 * se, n, k), Ci(p + 1.96 * se, n, k)]; prev = k
            row["rate_per_1000py"] = Rt(ev, Tm[mm].sum(), n); lr_t += list(Tm[mm]); lr_e += list(E[mm]); lr_g += [i] * n
        out["groups"].append(row)
    if len(set(lr_g)) >= 2:
        from statsmodels.duration.survfunc import survdiff; z, p = survdiff(np.array(lr_t), np.array(lr_e), np.array(lr_g)); out["logrank_p"] = St(p, len(lr_t), sig=3)
    return out
def cox(where, outcome, exposures, adjust=("age", "male"), landmark=0, split=None, max_n=120000):
    """Cox proportional hazards. exposures: {label: expression}; an expression that is a 0/1 condition gives a group contrast, a numeric variable is scaled per SD.
    landmark: start follow-up that many years after baseline. split: also report hazard ratios separately before and after that many years (non-proportional hazards)."""
    d = _pop(where)
    if len(d) > max_n: d = d.sample(max_n, random_state=0)
    Tm, E, ok = _tte(d, outcome, np.full(len(d), float(landmark)) if landmark else None); X = {}; note = {}
    for lab, ex in exposures.items():
        v = pd.Series(_val(d, ex), index=d.index)
        if v.dropna().nunique() > 2: v = (v - v.mean()) / v.std(); note[lab] = "per SD"
        X[lab] = v.values
    adjust = _names(adjust, [str(e).strip() for e in exposures.values()])
    for a in adjust: DG.var(a); X["adj_" + a] = pd.to_numeric(d[a], errors="coerce").astype(float).values
    Xm = pd.DataFrame(X); keep = ok & Xm.notna().all(1).values
    Xm = Xm[[c for c in Xm.columns if not c.startswith("adj_") or Xm.loc[keep, c].std() > 0]]   # an adjustment variable that is constant in this population (e.g. sex inside one sex) is dropped
    n, ev = int(keep.sum()), int(E[keep].sum()); out = dict(tool="cox", outcome=outcome, where=where, n=Cn(n), events=Cn(ev) if ev >= MIN_N else None, adjusted_for=list(adjust), hazard_ratios=[])
    if ev < MIN_EV: out["error"] = Lb(f"fewer than {MIN_EV} events"); return out
    reg(d.eid.values[keep], where, *[e for e in exposures.values() if not re.fullmatch(r"\s*[A-Za-z_]\w*\s*", str(e))])     # an exposure that is a plain variable is a menu choice, like the outcome: who lacks a value of it is not something a caller can aim at one person. A condition defines a group and is part of the key
    def fit(Tx, Ex, Xx, tag):
        b, se = _phreg(Tx, Ex, Xx.values); nn, ee = len(Tx), int(Ex.sum())
        for i, lab in enumerate(exposures):
            x = Xx[lab].values; pr = [ee, nn - ee] if lab in note else [int((x == 1).sum()), int((x == 0).sum()), int(Ex[x == 1].sum()), int(Ex[x == 0].sum())]   # a yes/no exposure: every cell of exposure x event must hold MIN_N people
            out["hazard_ratios"].append(dict(exposure=lab, period=Lb(tag), scale=note.get(lab, "yes vs no"), hr=St(np.exp(b[i]), nn, parts=pr), ci95=[St(np.exp(b[i] - 1.96 * se[i]), nn, parts=pr), St(np.exp(b[i] + 1.96 * se[i]), nn, parts=pr)], p=St(2 * stats.norm.sf(abs(b[i] / se[i])), nn, parts=pr, sig=3)))
    fit(Tm[keep], E[keep], Xm[keep], "all follow-up")
    if split:
        e1 = np.where(Tm > split, 0, E); t1 = np.minimum(Tm, split); k2 = keep & (Tm > split)
        if e1[keep].sum() >= MIN_EV: fit(t1[keep], e1[keep], Xm[keep], f"years 0-{split}")
        if E[k2].sum() >= MIN_EV: fit(Tm[k2] - split, E[k2], Xm[k2], f"after year {split}")
    return out
def _aj(Tm, E1, E2, at):
    o = np.argsort(Tm); t, e1, e2 = Tm[o], E1[o], E2[o]; n = len(t); risk = n - np.arange(n); f = np.where((e1 + e2) > 0, 1 - 1.0 / risk, 1.0); sb = np.concatenate([[1.0], np.cumprod(f)[:-1]])
    cif = np.cumsum(np.where(e1 == 1, sb / risk, 0.0)); i = np.searchsorted(t, at, side="right") - 1; return float(cif[i]) if i >= 0 else 0.0
def competing_risk(where, outcome, t=10, by=None):
    """Cumulative incidence with death from other causes as a competing event (Aalen-Johansen), next to the naive Kaplan-Meier figure."""
    d = _pop(where); te, prev, fu, o = _event(d, outcome); ok = ~prev & (fu > 0); E1 = np.isfinite(te) & ok; td = np.where(d.E_death.values == 1, d.T_death.values, np.nan); E2 = np.isfinite(td) & ~E1 & ok
    Tm = np.where(E1, te, np.where(E2, td, fu)); out = dict(tool="competing_risk", outcome=outcome, years=Lb(t), groups=[])
    for lab, m in _groups(d, by).items():
        mm = m & ok; n = int(mm.sum()); k1 = int((E1[mm] & (Tm[mm] <= t)).sum()); k2 = int((E2[mm] & (Tm[mm] <= t)).sum())
        if n < MIN_N or k1 < MIN_N: out["groups"].append(dict(group=lab, n=Cn(n) if n >= MIN_N else None)); continue
        reg(d.eid.values[mm], where, (by or {}).get(lab))
        out["groups"].append(dict(group=lab, n=Cn(n), events=Cn(k1), competing_deaths=Cn(k2) if k2 >= MIN_N else None, naive_km_pct=Ci(_km(Tm[mm], E1[mm].astype(int), t), n, k1), aalen_johansen_pct=Ci(_aj(Tm[mm], E1[mm].astype(int), E2[mm].astype(int), t), n, k1),
                                  death_without_event_pct=Ci(_aj(Tm[mm], E2[mm].astype(int), E1[mm].astype(int), t), n, k2) if k2 >= MIN_N else None))
    return out
def _rmst(Tm, E, tau):
    o = np.argsort(Tm); t, e = Tm[o], E[o]; n = len(t); s = np.cumprod(np.where(e == 1, 1 - 1.0 / (n - np.arange(n)), 1.0)); tt = np.concatenate([[0], np.minimum(t, tau)]); ss = np.concatenate([[1.0], s]); return float(np.sum(np.diff(tt) * ss[:-1]) + (tau - tt[-1]) * ss[-1])
def rmst(where, outcome, tau=10, by=None):
    """Restricted mean event-free time up to tau years per group, and the difference between the first two groups with a bootstrap 95% interval."""
    d = _pop(where); Tm, E, ok = _tte(d, outcome); out = dict(tool="rmst", outcome=outcome, tau=tau, groups=[]); vals = []; rng = np.random.default_rng(0)
    for lab, m in _groups(d, by).items():
        mm = m & ok; nn = int(mm.sum())
        if nn < 50 or E[mm].sum() < MIN_N: out["groups"].append(dict(group=lab, n=None)); continue
        reg(d.eid.values[mm], where, (by or {}).get(lab)); v = _rmst(Tm[mm], E[mm], tau); ix = np.where(mm)[0]; bs = [_rmst(Tm[j], E[j], tau) for j in (rng.choice(ix, len(ix)) for _ in range(40))]; vals.append((v, bs, nn)); out["groups"].append(dict(group=lab, n=Cn(nn), event_free_years=St(v, nn), years_lost=St(tau - v, nn)))
    if len(vals) >= 2: dd = np.array(vals[0][1]) - np.array(vals[1][1]); nn = min(vals[0][2], vals[1][2]); out["difference_first_minus_second"] = St(vals[0][0] - vals[1][0], nn); out["ci95"] = [St(np.percentile(dd, 2.5), nn), St(np.percentile(dd, 97.5), nn)]
    return out
def incidence_rate(where, outcome, by=None):
    """Events, person-years and rate per 1000 person-years; with two groups also the crude and the age/sex-standardised (Mantel-Haenszel) rate ratio, first group vs second."""
    d = _pop(where); Tm, E, ok = _tte(d, outcome); G = _groups(d, by); out = dict(tool="incidence_rate", outcome=outcome, groups=[])
    for lab, m in G.items():
        mm = m & ok; n = int(mm.sum()); ev = int(E[mm].sum())
        if n >= MIN_N: reg(d.eid.values[mm], where, (by or {}).get(lab))
        out["groups"].append(dict(group=lab, n=Cn(n) if n >= MIN_N else None, events=Cn(ev) if ev >= MIN_N else None, person_years=St(Tm[mm].sum(), n, 0), rate_per_1000py=Rt(ev, Tm[mm].sum(), n) if ev >= MIN_N else None))
    if len(G) == 2:
        (a, ma), (b, mb) = list(G.items()); sel = (ma | mb) & ok; r = _mh(Tm[sel], E[sel], ma[sel].astype(int), _strata(d)[sel])
        if r and r[2] >= MIN_N and r[3] >= MIN_N: nn = int(sel.sum()); pr = [r[2], r[3]]; out["standardised_rate_ratio"] = St(r[0], nn, parts=pr); out["ci95"] = [St(r[0] * np.exp(-1.96 * r[1]), nn, parts=pr), St(r[0] * np.exp(1.96 * r[1]), nn, parts=pr)]
    return out
def landmark_cox(family, where, outcome, landmarks=(0, 2, 4), horizon=5, adjust=("age", "male")):
    """Time-updated biomarker: at each landmark year the most recent primary-care value (previous 2 years) predicts the outcome over the next `horizon` years. HR per SD."""
    adjust = _names(adjust); d = _pop(where); [DG.var(a) for a in adjust]; L = labs(family); L = L[L.eid.isin(d.eid.values)]; out = dict(tool="landmark_cox", family=family, outcome=outcome, horizon=horizon, landmarks=[])
    for lm in landmarks:
        v = L[(L.yr0 > lm - 2) & (L.yr0 <= lm)].sort_values("yr0").groupby("eid").value.last(); x = d.eid.map(v).values.astype(float); Tm, E, ok = _tte(d, outcome, np.full(len(d), float(lm)), horizon)
        A = np.column_stack([x] + [pd.to_numeric(d[a], errors="coerce").values + (lm if a == "age" else 0) for a in adjust]); keep = ok & np.isfinite(A).all(1)
        nn, ee = int(keep.sum()), int(E[keep].sum()); pr = [ee, nn - ee]
        if ee < MIN_EV: out["landmarks"].append(dict(landmark_year=Lb(lm), n=Cn(nn) if nn >= MIN_N else None, note="fewer than 20 events")); continue
        reg(d.eid.values[keep], where); A = A[keep]; sd = A[:, 0].std(); A[:, 0] = (A[:, 0] - A[:, 0].mean()) / sd; b, se = _phreg(Tm[keep], E[keep], A)
        out["landmarks"].append(dict(landmark_year=Lb(lm), n=Cn(nn), events=Cn(ee), sd_of_biomarker=St(sd, nn, 2), hr_per_sd=St(np.exp(b[0]), nn, parts=pr), ci95=[St(np.exp(b[0] - 1.96 * se[0]), nn, parts=pr), St(np.exp(b[0] + 1.96 * se[0]), nn, parts=pr)]))
    return out

# ================================================================== disease flow
def _index_origin(d, index):
    """years from baseline to an incident index diagnosis; people without an incident index are dropped."""
    t = dx()["t_" + index[3:]].reindex(d.eid.values).values.astype(float); keep = (t > 0) & (t < d.fu.values); return d[keep], t[keep]
def disease_after(where, high, low, diseases_list=None, index=None, t=10, min_events=20, top=10, landmark=0):
    """Which new diagnoses follow? Compares two strata of the population (`high` vs `low`, each a where-expression) for every disease: events, age/sex-standardised rate ratio
    (Mantel-Haenszel) and cumulative incidence at t years. index="dx:<disease>" restarts the clock at an incident diagnosis of that disease (only people who develop it);
    landmark=N starts follow-up N years after baseline (use it when the strata are defined by trajectory features measured over years 0-N)."""
    min_events = max(min_events, MIN_N)
    d = _pop(where); origin = None
    if index: d, origin = _index_origin(d, index)
    elif landmark: origin = np.full(len(d), float(landmark))
    g1 = _ev(d, high); g0 = _ev(d, low); sel = g1 | g0; n1, n0 = int(g1.sum()), int(g0.sum())
    if n1 < 50 or n0 < 50: return dict(tool="disease_after", error="a stratum has fewer than 50 people", n_high=Cn(n1) if n1 >= MIN_N else None, n_low=Cn(n0) if n0 >= MIN_N else None)
    reg(d.eid.values[g1], where, high); reg(d.eid.values[g0], where, low)
    st = _strata(d, origin); rows = []; names = diseases_list or [x for x in diseases() if not (index and x == index[3:])] + ["death"]
    for oc in names:
        Tm, E, ok = _tte(d, oc, origin); m = sel & ok; r = _mh(Tm[m], E[m], g1[m].astype(int), st[m])
        if not r or r[2] < min_events or r[3] < min_events: continue
        a1, a0 = m & g1, m & g0; nn = int(m.sum()); k1 = int((E[a1] & (Tm[a1] <= t)).sum()); k0 = int((E[a0] & (Tm[a0] <= t)).sum()); pr = [r[2], r[3]]
        rows.append(dict(disease=oc, events_high=Cn(r[2]), events_low=Cn(r[3]), rate_ratio=St(r[0], nn, parts=pr), ci95=[St(r[0] * np.exp(-1.96 * r[1]), nn, parts=pr), St(r[0] * np.exp(1.96 * r[1]), nn, parts=pr)], se_log=St(r[1], nn, 4, parts=pr),
                         cuminc_high_pct=Ci(_km(Tm[a1], E[a1], t), int(a1.sum()), k1) if k1 >= MIN_N else None, cuminc_low_pct=Ci(_km(Tm[a0], E[a0], t), int(a0.sum()), k0) if k0 >= MIN_N else None))
    rows = sorted(rows, key=lambda x: -(x["rate_ratio"] or 0)); out = dict(tool="disease_after", where=where, high=high, low=low, index=index, landmark=landmark, n_high=Cn(n1), n_low=Cn(n0), years_for_cuminc=Lb(t), diseases_tested=St(len(rows), n1 + n0, 0), note="rate ratios are standardised for age (5-year bands) and sex")
    if diseases_list: out["results"] = rows
    else: out["highest_ratio"] = rows[:top]; out["lowest_ratio"] = rows[-min(5, len(rows)):]
    return out
def comorbidity_contrast(where, high, low, diseases_list=None, top=10, min_cases=20):
    """Which diagnoses were ALREADY recorded before baseline more often in one stratum than the other: age/sex-standardised prevalence ratio (high vs low)."""
    min_cases = max(min_cases, MIN_N)
    d = _pop(where); g1 = _ev(d, high); g0 = _ev(d, low); sel = g1 | g0; st = _strata(d); rows = []; n1, n0 = int(g1.sum()), int(g0.sum())
    if n1 < 50 or n0 < 50: return dict(tool="comorbidity_contrast", error="a stratum has fewer than 50 people")
    reg(d.eid.values[g1], where, high); reg(d.eid.values[g0], where, low); X = dx().reindex(d.eid.values); nn = int(sel.sum())
    for oc in (diseases_list or diseases()):
        p = (X["t_" + oc].values <= 0); r = _mh(np.ones(sel.sum()), p[sel].astype(int), g1[sel].astype(int), st[sel])
        if not r or r[2] < min_cases or r[3] < min_cases: continue
        pr = [r[2], r[3]]; rows.append(dict(disease=oc, prevalence_high_pct=Pc(int(p[g1].sum()), n1), prevalence_low_pct=Pc(int(p[g0].sum()), n0), prevalence_ratio=St(r[0], nn, parts=pr), ci95=[St(r[0] * np.exp(-1.96 * r[1]), nn, parts=pr), St(r[0] * np.exp(1.96 * r[1]), nn, parts=pr)], se_log=St(r[1], nn, 4, parts=pr)))
    rows = sorted(rows, key=lambda x: -(x["prevalence_ratio"] or 0)); out = dict(tool="comorbidity_contrast", n_high=Cn(n1), n_low=Cn(n0), diseases_tested=St(len(rows), nn, 0))
    if diseases_list: out["results"] = rows
    else: out["highest_ratio"] = rows[:top]; out["lowest_ratio"] = rows[-min(5, len(rows)):]
    return out
def disease_order(where, a, b):
    """Among people who have both diagnoses on record: which came first, and how far apart."""
    d = _pop(where); X = dx().reindex(d.eid.values); ta, tb_ = X["t_" + a].values.astype(float), X["t_" + b].values.astype(float); both = np.isfinite(ta) & np.isfinite(tb_); n = int(both.sum())
    if n < 50: return dict(tool="disease_order", error="fewer than 50 people with both", n=Cn(n) if n >= MIN_N else None)
    reg(d.eid.values[both], where); gap = (tb_ - ta)[both]; af = gap > 30 / 365.25; bf = gap < -30 / 365.25
    return dict(tool="disease_order", a=a, b=b, n_with_both=Cn(n), pct_a_first=_share(af), pct_b_first=_share(bf), pct_within_30_days=_share(~af & ~bf), median_years_a_to_b_when_a_first=Qt(np.median(gap[af]), .5, int(af.sum()), 2) if af.sum() >= MIN_N else None,
                median_years_b_to_a_when_b_first=Qt(np.median(-gap[bf]), .5, int(bf.sum()), 2) if bf.sum() >= MIN_N else None)

# ================================================================== drugs and biomarkers around an index
def _index_table(index):
    if index.startswith("rx:"): r = rxidx(); return r[r.cls == index[3:]][["eid", "idx"]]
    t = dx()["t_" + index[3:]]; t = t[t > 0]; P = person().set_index("eid"); return pd.DataFrame({"eid": t.index.values, "idx": (P.day_0.reindex(t.index).values + t.values * 365.25)})
def _controls(index, seed=0):
    """people without the index, given a pseudo-index date drawn from indexed people of the same sex and 5-year birth band (so age and calendar period match)."""
    key = ("ctl", index)
    if key not in _tb._C:
        P = person()[["eid", "male", "birth_day"]]; s = _index_table(index).merge(P, on="eid"); s["band"] = (s.birth_day // 1826).astype(int) * 10 + s.male
        pool = rxspan().merge(P, on="eid"); pool = pool[~pool.eid.isin(s.eid.values)]; pool["band"] = (pool.birth_day // 1826).astype(int) * 10 + pool.male; rng = np.random.default_rng(seed); out = []
        for bnd, g in pool.groupby("band"):
            src = s.idx.values[s.band.values == bnd]
            if len(src) >= 5: out.append(pd.DataFrame({"eid": g.eid.values, "idx": rng.choice(src, len(g)), "f": g.first_rx_day.values, "l": g.last_rx_day.values}))
        c = pd.concat(out); _tb._C[key] = c[(c.idx >= c.f + 365) & (c.idx <= c.l)][["eid", "idx"]]
    return _tb._C[key]
def _rel(family, table, eids=None, relative_ref=None):
    L = labs(family) if relative_ref is None else _ranked(family, relative_ref); L = L.merge(table, on="eid")
    if eids is not None: L = L[L.eid.isin(eids)]
    return L.assign(x=(L.day - L.idx) / 365.25)
def _change(L, pre, post):
    a = L[(L.x >= pre[0]) & (L.x < pre[1])].groupby("eid").value.mean(); b = L[(L.x >= post[0]) & (L.x <= post[1])].groupby("eid").value.mean(); j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna(); return j.b - j.a
def _did(family, index, where, pre, post, relative_ref=None):
    eids = None if where in (None, "", "all") else set(_pop(where).eid.values); cs = _change(_rel(family, _index_table(index), eids, relative_ref), pre, post); cc = _change(_rel(family, _controls(index), eids, relative_ref), pre, post)
    if len(cs) < 30 or len(cc) < 30: return None
    se = float(np.sqrt(cs.var() / len(cs) + cc.var() / len(cc))); return dict(n=len(cs), n_controls=len(cc), change=float(cs.mean()), control_change=float(cc.mean()), did=float(cs.mean() - cc.mean()), se=se, ids=cs.index.values)
SD_REF = {}
def _sd(family):
    if family not in SD_REF: SD_REF[family] = float(labs(family).groupby("eid").value.mean().std())
    return SD_REF[family]
def event_study(family, index, where="all", bins=(-3, -2, -1, 0, 0.5, 1, 2, 3, 5), relative_ref=None):
    """Mean within-person change of a biomarker in each time bin around an index (index = "rx:<drug class>" first prescription, or "dx:<disease>" first diagnosis after baseline),
    relative to the year before the index, next to the change in matched people without the index (same sex, birth band and calendar date). did = starters minus controls."""
    eids = None if where in (None, "", "all") else set(_pop(where).eid.values); Ls = _rel(family, _index_table(index), eids, relative_ref); Lc = _rel(family, _controls(index), eids, relative_ref); out = dict(tool="event_study", family=family, index=index, where=where, reference_period="year before index", bins=[])
    for lo, hi in zip(bins[:-1], bins[1:]):
        if lo == -1 and hi == 0: continue
        cs, cc = _change(Ls, (-1, 0), (lo, hi - 1e-9)), _change(Lc, (-1, 0), (lo, hi - 1e-9))
        if len(cs) < 30 or len(cc) < 30: out["bins"].append(dict(years=Lb([lo, hi]), n=Cn(len(cs)) if len(cs) >= MIN_N else None)); continue
        reg(cs.index.values, where); nn = len(cs); se = np.sqrt(cs.var() / len(cs) + cc.var() / len(cc)); out["bins"].append(dict(years=Lb([lo, hi]), n=Cn(nn), change=St(cs.mean(), nn), control_change=St(cc.mean(), len(cc)), did=St(cs.mean() - cc.mean(), nn), ci95=[St(cs.mean() - cc.mean() - 1.96 * se, nn), St(cs.mean() - cc.mean() + 1.96 * se, nn)]))
    pre = Ls[(Ls.x >= -1) & (Ls.x < 0)].groupby("eid").value.mean(); out["pre_index_mean"] = St(pre.mean(), len(pre), 2); out["unit"] = "percentile points" if relative_ref else "biomarker units"; return out
def drug_scan(family, classes=None, where="all", pre=(-1, 0), post=(1, 3), relative_ref=None):
    """For one biomarker, rank drug classes by what follows their first prescription: change from the year before to years 1-3 after, minus the change in matched non-starters (did), also in SD units."""
    r = rxidx(); rows = []
    for c in (classes or sorted(r.cls.unique())):
        x = _did(family, "rx:" + c, where, pre, post, relative_ref)
        if x: reg(x["ids"], where); n = x["n"]; rows.append(dict(drug_class=c, n=Cn(n), change=St(x["change"], n), control_change=St(x["control_change"], x["n_controls"]), did=St(x["did"], n), ci95=[St(x["did"] - 1.96 * x["se"], n), St(x["did"] + 1.96 * x["se"], n)], did_sd=St(x["did"] / (_sd(family) if not relative_ref else 28.9), n, 3), se=St(x["se"], n, 4)))
    return dict(tool="drug_scan", family=family, where=where, pre=list(pre), post=list(post), unit="percentile points" if relative_ref else "biomarker units", classes=sorted(rows, key=lambda z: -(z["did"] or 0)))
def biomarker_scan(drug_class=None, families=("weight", "sbp", "hba1c", "ldl", "hdl", "tg", "egfr", "glucose"), where="all", pre=(-1, 0), post=(1, 3), index=None):
    """For one drug class (or, with index="dx:<disease>", one first diagnosis after baseline), rank biomarkers by the standardised change that follows it
    (year before -> years 1-3 after, minus the change in matched people without the index, in SD of the biomarker)."""
    rows = []; index = index or ("rx:" + drug_class)
    for f in families:
        x = _did(f, index, where, pre, post)
        if x: reg(x["ids"], where); n = x["n"]; sd = _sd(f); rows.append(dict(biomarker=f, n=Cn(n), did=St(x["did"], n), did_sd=St(x["did"] / sd, n, 3), ci95_sd=[St((x["did"] - 1.96 * x["se"]) / sd, n, 3), St((x["did"] + 1.96 * x["se"]) / sd, n, 3)], se_sd=St(x["se"] / sd, n, 4)))
    return dict(tool="biomarker_scan", index=Lb(index), where=where, pre=list(pre), post=list(post), biomarkers=sorted(rows, key=lambda z: -abs(z["did_sd"] or 0)))
def persistence(drug_class, where="all", by=None, years=(1, 2, 5)):
    """Share of starters still being prescribed the class N years after the first prescription (last prescription at least N years after the first; only people whose record extends that far)."""
    r = rxidx(); r = r[r.cls == drug_class].merge(person(), on="eid"); r = r if where in (None, "", "all") else r[_ev(r, where)]; out = dict(tool="persistence", drug_class=drug_class, n_starters=Cn(len(r)) if len(r) >= MIN_N else None, groups=[])
    for lab, m in _groups(r, by).items():
        g = r[m]; ng = len(g); row = dict(group=lab, n=Cn(ng) if ng >= MIN_N else None)
        if ng >= MIN_N: reg(g.eid.values, where, (by or {}).get(lab))
        for y in years:
            obs = g[(g.last_rx_day - g.idx) >= y * 365.25]; row[Lb(f"still_prescribed_{y}y_pct")] = _share((obs["last"] - obs.idx) >= y * 365.25) if len(obs) >= 30 else None
        row["median_prescriptions"] = Qt(g.scripts.median(), .5, ng, 0) if ng >= MIN_N else None; out["groups"].append(row)
    return out
def time_to_target(family, drug_class, below=None, above=None, where="all", by=None, horizons=(1, 2)):
    """Among starters of a drug class who were not at target in the year before, the share whose biomarker reaches the target (value < below, or > above) within N years (Kaplan-Meier over measurement times)."""
    L = _rel(family, _index_table("rx:" + drug_class)); hit = (lambda v: v < below) if below is not None else (lambda v: v > above); pre = L[(L.x >= -1) & (L.x < 0)].sort_values("x").groupby("eid").value.last(); pre = pre[~hit(pre)]
    post = L[(L.x > 0) & L.eid.isin(pre.index)]; first = post[hit(post.value)].groupby("eid").x.min(); last = post.groupby("eid").x.max(); d = person().set_index("eid").reindex(last.index)
    if where not in (None, "", "all"): keep = _ev(d, where); d, last = d[keep], last[keep]
    Tm = np.where(d.index.isin(first.index), first.reindex(d.index).values, last.values); E = d.index.isin(first.index).astype(int); out = dict(tool="time_to_target", family=family, drug_class=drug_class, target=Lb(f"< {below}" if below is not None else f"> {above}"), groups=[])
    for lab, m in _groups(d, by).items():
        nn = int(m.sum())
        if nn < 50: out["groups"].append(dict(group=lab, n=None)); continue
        reg(d.index.values[m], where, (by or {}).get(lab)); row = dict(group=lab, n=Cn(nn))
        for h in horizons: kk = int((E[m] & (Tm[m] <= h)).sum()); row[Lb(f"reached_within_{h}y_pct")] = Ci(_km(Tm[m], E[m], h), nn, kk, 1) if (kk == 0 or kk >= MIN_N) else None
        out["groups"].append(row)
    return out
def drug_use(where="all", top=20):
    """Share of the population (primary-care record covering baseline) being prescribed each drug class at baseline, and the ratio to everyone else of the same age and sex."""
    Pg = person(); Pg = Pg[Pg.gp == 1]; d = Pg if where in (None, "", "all") else Pg[_ev(Pg, where)]; r = rxidx().merge(Pg[["eid", "day_0"]], on="eid"); act = r[(r.idx <= r.day_0) & (r["last"] >= r.day_0 - 180)]; rows = []
    if len(d) < 50: return dict(tool="drug_use", error="fewer than 50 people with prescription records")
    reg(d.eid.values, where); inpop = Pg.eid.isin(d.eid.values).values; st = _strata(Pg); nin = int(inpop.sum())
    for c, g in act.groupby("cls"):
        on = Pg.eid.isin(g.eid.values).values; k = int(on[inpop].sum())
        if k < MIN_N: continue
        row = dict(drug_class=c, pct=Pc(k, nin))
        if where not in (None, "", "all"):
            m = _mh(np.ones(len(Pg)), on.astype(int), inpop.astype(int), st); pr = [k, int(on[~inpop].sum())]; row["ratio_vs_others_same_age_sex"] = St(m[0], len(Pg), parts=pr) if m else None; row["se_log"] = St(m[1], len(Pg), 4, parts=pr) if m else None; row["n_on"] = Cn(k)
        rows.append(row)
    return dict(tool="drug_use", where=where, n=Cn(nin), classes=sorted(rows, key=lambda z: -(z["pct"] or 0))[:top] if where in (None, "", "all") else sorted(rows, key=lambda z: -(z.get("ratio_vs_others_same_age_sex") or 0))[:top])

# ================================================================== longitudinal
def mixed_model(family, where, group, axis="baseline", window=(0, 6), max_people=3000, relative_ref=None):
    """Linear mixed model (random intercept and slope per person): value ~ time * group + age + sex. Returns the yearly slope in the reference group and the slope difference for `group` (a where-expression)."""
    import statsmodels.formula.api as smf
    d = _pop(where); L = _series(family, d, axis, relative_ref); L = L[(L.x >= window[0]) & (L.x <= window[1])]; n = L.groupby("eid").size(); L = L[L.eid.isin(n[n >= 3].index)]
    Pf = d.set_index("eid"); g = pd.Series(_ev(Pf, group).astype(int), index=Pf.index); L = L.assign(g=L.eid.map(g).values, age=L.eid.map(Pf.age).values, male=L.eid.map(Pf.male).values).dropna(subset=["g", "age", "male"]); ids = L.eid.unique(); rng = np.random.default_rng(0)
    if len(ids) > max_people:
        g1 = [i for i in ids if g.get(i, 0) == 1]; g0 = [i for i in ids if g.get(i, 0) == 0]; k = max_people // 2; keep = set(rng.choice(g1, min(k, len(g1)), replace=False)) | set(rng.choice(g0, min(k, len(g0)), replace=False)); L = L[L.eid.isin(keep)]
    n1, n0 = L[L.g == 1].eid.nunique(), L[L.g == 0].eid.nunique()
    if n1 < 30 or n0 < 30: return dict(tool="mixed_model", error="fewer than 30 people in a group", n_group=Cn(n1) if n1 >= MIN_N else None, n_reference=Cn(n0) if n0 >= MIN_N else None)
    reg(L[L.g == 1].eid.unique(), where, group); nn = n1 + n0; pr = [n1, n0]
    r = smf.mixedlm("value ~ x * g + age + male", L, groups=L["eid"], re_formula="~x").fit(method="lbfgs", disp=False); ci = r.conf_int()
    return dict(tool="mixed_model", family=family, group=group, window=list(window), n_group=Cn(n1), n_reference=Cn(n0), measurements=St(len(L), nn, 0), slope_reference_per_year=St(r.params["x"], nn), slope_difference_per_year=St(r.params["x:g"], nn, parts=pr), ci95=[St(ci.loc["x:g", 0], nn, parts=pr), St(ci.loc["x:g", 1], nn, parts=pr)],
                p=St(r.pvalues['x:g'], nn, parts=pr, sig=3), level_difference_at_start=St(r.params["g"], nn, parts=pr), sd_random_slope=St(np.sqrt(max(r.cov_re.iloc[1, 1], 0)), nn), unit="percentile points" if relative_ref else "biomarker units")
def _person_stats(family, pop, axis, window, min_n=4, relative_ref=None):
    L = _series(family, pop, axis, relative_ref); L = L[(L.x >= window[0]) & (L.x <= window[1])].sort_values(["eid", "x"]); g = L.groupby("eid"); n = g.value.size(); s = pd.DataFrame({"n": n, "mean": g.value.mean(), "sd": g.value.std()})
    L["dv"] = g.value.diff().abs(); s["arv"] = L.groupby("eid").dv.mean(); s["cv"] = 100 * s.sd / s["mean"]; return s[s.n >= min_n], L
def variability(family, where="all", axis="baseline", window=(0, 6), outcome=None, t=6, by=None):
    """Visit-to-visit variability of a biomarker per person (SD, coefficient of variation, mean absolute successive difference; >=4 measurements). With `outcome` (baseline axis): events after the window
    by third of SD, and the hazard ratio per SD of variability adjusted for the person's mean level, age and sex."""
    d = _pop(where); s, _ = _person_stats(family, d, axis, window); n = len(s)
    if n < 50: return dict(tool="variability", error="fewer than 50 people with >=4 measurements", n=Cn(n) if n >= MIN_N else None)
    reg(s.index.values, where); out = dict(tool="variability", family=family, where=where, window=list(window), n=Cn(n), mean_within_person_sd=St(s.sd.mean(), n), median_cv_pct=Qt(s.cv.median(), .5, n, 2), mean_abs_successive_difference=St(s.arv.mean(), n), correlation_sd_with_mean=St(s.sd.corr(s["mean"]), n, 2))
    Pf = d.set_index("eid").join(s, how="inner")
    if by: out["by"] = [dict(group=k, n=Cn(int(m.sum())) if m.sum() >= MIN_N else None, mean_within_person_sd=St(Pf.sd[m].mean(), int(m.sum())) if m.sum() >= 30 else None) for k, m in ((k, _ev(Pf, w)) for k, w in by.items())]
    if outcome and axis == "baseline":
        Pr = Pf.reset_index(); Tm, E, ok = _tte(Pr, outcome, np.full(len(Pr), float(window[1]))); lo, hi = Pf.sd.quantile([1 / 3, 2 / 3]); rows = []
        for lab, m in (("lowest third of variability", Pf.sd.values <= lo), ("middle third", (Pf.sd.values > lo) & (Pf.sd.values <= hi)), ("highest third of variability", Pf.sd.values > hi)):
            mm = m & ok; k = int((E[mm] & (Tm[mm] <= t)).sum()); rows.append(dict(group=lab, n=Cn(int(mm.sum())), cuminc_pct=Ci(_km(Tm[mm], E[mm], t), int(mm.sum()), k) if k >= MIN_N else None))
        out["outcome_after_window"] = dict(outcome=outcome, years=Lb(t), groups=rows); A = np.column_stack([(Pf.sd - Pf.sd.mean()) / Pf.sd.std(), (Pf["mean"] - Pf["mean"].mean()) / Pf["mean"].std(), Pf.age, Pf.male]); keep = ok & np.isfinite(A).all(1)
        if E[keep].sum() >= MIN_EV: nn, ee = int(keep.sum()), int(E[keep].sum()); pr = [ee, nn - ee]; b, se = _phreg(Tm[keep], E[keep], A[keep]); out["hr_per_sd_of_variability_adjusted_for_mean_level"] = St(np.exp(b[0]), nn, parts=pr); out["ci95"] = [St(np.exp(b[0] - 1.96 * se[0]), nn, parts=pr), St(np.exp(b[0] + 1.96 * se[0]), nn, parts=pr)]
    return out
def time_in_range(family, where="all", axis="baseline", window=(0, 6), lo=None, hi=None, by=None, outcome=None, t=6):
    """Share of each person's observed time (linear interpolation between measurements) with the biomarker inside [lo, hi]; share of people in range at least 70% of the time; optional outcome after the window by that split."""
    d = _pop(where); L = _series(family, d, axis); L = L[(L.x >= window[0]) & (L.x <= window[1])].sort_values(["eid", "x"]); lo_ = -np.inf if lo is None else lo; hi_ = np.inf if hi is None else hi
    L["nx"] = L.groupby("eid").x.shift(-1); L["nv"] = L.groupby("eid").value.shift(-1); S = L.dropna(subset=["nx"]); dt = (S.nx - S.x).values; a, b = S.value.values, S.nv.values; inr = lambda v: (v >= lo_) & (v <= hi_)
    frac = np.where(inr(a) & inr(b), 1.0, np.where(inr(a) | inr(b), 0.5, 0.0)); tir = pd.Series(frac * dt, index=S.eid.values).groupby(level=0).sum() / pd.Series(dt, index=S.eid.values).groupby(level=0).sum(); span = pd.Series(dt, index=S.eid.values).groupby(level=0).sum(); tir = tir[span >= 2]
    if len(tir) < 50: return dict(tool="time_in_range", error="fewer than 50 people with >=2 years of observed time")
    n = len(tir); reg(tir.index.values, where); out = dict(tool="time_in_range", family=family, where=where, range=Lb([lo, hi]), n=Cn(n), mean_time_in_range_pct=St(100 * tir.mean(), n, 1), pct_people_in_range_70plus=_share(tir >= 0.7), pct_people_never_in_range=_share(tir == 0)); Pf = d.set_index("eid").reindex(tir.index)
    if by: out["by"] = [dict(group=k, n=Cn(int(m.sum())) if m.sum() >= MIN_N else None, mean_time_in_range_pct=St(100 * tir[m].mean(), int(m.sum()), 1) if m.sum() >= 30 else None) for k, m in ((k, _ev(Pf, w)) for k, w in by.items())]
    if outcome and axis == "baseline":
        Pr = Pf.rename_axis("eid").reset_index(); Tm, E, ok = _tte(Pr, outcome, np.full(len(Pr), float(window[1]))); rows = []
        for lab, m in (("in range >=70% of the time", tir.values >= 0.7), ("in range <30% of the time", tir.values < 0.3)):
            mm = m & ok; k = int((E[mm] & (Tm[mm] <= t)).sum()); rows.append(dict(group=lab, n=Cn(int(mm.sum())), cuminc_pct=Ci(_km(Tm[mm], E[mm], t), int(mm.sum()), k) if k >= MIN_N else None))
        out["outcome_after_window"] = dict(outcome=outcome, years=Lb(t), groups=rows)
    return out
def cumulative_exposure(family, where="all", window=(0, 6), threshold=0.0, outcome="mace", t=6):
    """Time-weighted mean excess of a biomarker above a threshold over the window (e.g. LDL-C above 1.8 = 'LDL burden'); outcome after the window by third of burden and hazard ratio per SD (age, sex adjusted)."""
    d = _pop(where); L = _series(family, d, "baseline"); L = L[(L.x >= window[0]) & (L.x <= window[1])].sort_values(["eid", "x"]); L["nx"] = L.groupby("eid").x.shift(-1); L["nv"] = L.groupby("eid").value.shift(-1); S = L.dropna(subset=["nx"]); dt = (S.nx - S.x).values
    ex = (np.maximum(S.value.values - threshold, 0) + np.maximum(S.nv.values - threshold, 0)) / 2; span = pd.Series(dt, index=S.eid.values).groupby(level=0).sum(); bur = (pd.Series(ex * dt, index=S.eid.values).groupby(level=0).sum() / span)[span >= 2]
    if len(bur) < 100: return dict(tool="cumulative_exposure", error="fewer than 100 people with >=2 years of observed time")
    n = len(bur); reg(bur.index.values, where); Pf = d.set_index("eid").reindex(bur.index).rename_axis("eid").reset_index(); Tm, E, ok = _tte(Pf, outcome, np.full(len(Pf), float(window[1]))); lo, hi = bur.quantile([1 / 3, 2 / 3]); rows = []
    for lab, m in (("lowest third of burden", bur.values <= lo), ("middle third", (bur.values > lo) & (bur.values <= hi)), ("highest third of burden", bur.values > hi)):
        mm = m & ok; k = int((E[mm] & (Tm[mm] <= t)).sum()); rows.append(dict(group=lab, n=Cn(int(mm.sum())), mean_burden=St(bur.values[mm].mean(), int(mm.sum())), cuminc_pct=Ci(_km(Tm[mm], E[mm], t), int(mm.sum()), k) if k >= MIN_N else None))
    out = dict(tool="cumulative_exposure", family=family, threshold=threshold, window=list(window), n=Cn(n), mean_burden=St(bur.mean(), n), outcome=outcome, years=Lb(t), groups=rows); A = np.column_stack([(bur.values - bur.mean()) / bur.std(), Pf.age, Pf.male]); keep = ok & np.isfinite(A).all(1)
    if E[keep].sum() >= MIN_EV: nn, ee = int(keep.sum()), int(E[keep].sum()); pr = [ee, nn - ee]; b, se = _phreg(Tm[keep], E[keep], A[keep]); out["hr_per_sd_of_burden"] = St(np.exp(b[0]), nn, parts=pr); out["ci95"] = [St(np.exp(b[0] - 1.96 * se[0]), nn, parts=pr), St(np.exp(b[0] + 1.96 * se[0]), nn, parts=pr)]
    return out
def pre_event(family, outcome, where="all", years_back=6, relative_ref="all"):
    """Trajectory BEFORE an event: for people who had the outcome after baseline, the biomarker (as a percentile for sex, age band and calendar period) in each year before the event,
    next to matched people without the event (same sex and birth band, aligned at the same calendar date)."""
    d = _pop(where); te, prev, fu, o = _event(d, outcome); case = np.isfinite(te) & ~prev; P = d[["eid", "male", "birth_day", "day_0"]].copy(); P["te"] = te; cases = P[case].assign(idx=lambda z: z.day_0 + z.te * 365.25); cases["band"] = (cases.birth_day // 1826).astype(int) * 10 + cases.male
    ctl = P[~np.isfinite(te) & ~prev].copy(); ctl["band"] = (ctl.birth_day // 1826).astype(int) * 10 + ctl.male; rng = np.random.default_rng(0); parts = []
    for bnd, g in ctl.groupby("band"):
        src = cases.idx.values[cases.band.values == bnd]
        if len(src) >= 5: parts.append(pd.DataFrame({"eid": g.eid.values, "idx": rng.choice(src, len(g))}))
    if len(cases) < 50 or not parts: return dict(tool="pre_event", error="fewer than 50 cases")
    reg(cases.eid.values, where); ctl = pd.concat(parts); Ls, Lc = _rel(family, cases[["eid", "idx"]], None, relative_ref), _rel(family, ctl, None, relative_ref); out = dict(tool="pre_event", family=family, outcome=outcome, where=where, n_cases=Cn(len(cases)), unit="percentile (50 = typical for sex, age and period)" if relative_ref else "biomarker units", years_before=[])
    for k in range(years_back, 0, -1):
        a = Ls[(Ls.x >= -k) & (Ls.x < -k + 1)].groupby("eid").value.mean(); b = Lc[(Lc.x >= -k) & (Lc.x < -k + 1)].groupby("eid").value.mean(); na = len(a)
        if len(a) < 30 or len(b) < 30: out["years_before"].append(dict(years_before_event=Lb([k, k - 1]), n_cases=Cn(na) if na >= MIN_N else None)); continue
        se = np.sqrt(a.var() / len(a) + b.var() / len(b)); out["years_before"].append(dict(years_before_event=Lb([k, k - 1]), n_cases=Cn(na), cases_mean=St(a.mean(), na, 2), controls_mean=St(b.mean(), len(b), 2), difference=St(a.mean() - b.mean(), na, 2), ci95=[St(a.mean() - b.mean() - 1.96 * se, na, 2), St(a.mean() - b.mean() + 1.96 * se, na, 2)]))
    return out
def trajectory_classes(family, where="all", axis="baseline", grid=(0, 1, 2, 3, 4, 5, 6), center=False, kmax=6, relative_ref=None, outcomes=(("mace", 6), ("death", 6))):
    """Chooses the number of trajectory classes by BIC (Gaussian mixture on the gridded trajectories, k = 2..kmax), then reports the classes like `subtypes`."""
    from sklearn.mixture import GaussianMixture
    d = _pop(where); M = _tb._grid(family, d, axis, list(grid), max(3, len(grid) - 3), center, relative_ref)
    if len(M) < 300: return dict(tool="trajectory_classes", error="fewer than 300 people with enough measurements")
    V = M.values - (M.values[:, [0]] if center else 0); V = V / np.nanstd(M.values); bic = {k: float(GaussianMixture(k, covariance_type="diag", n_init=2, random_state=0).fit(V).bic(V)) for k in range(2, kmax + 1)}; best = min(bic, key=bic.get)
    out = subtypes(family, where, axis, grid, best, center, outcomes=outcomes, relative_ref=relative_ref); out["tool"] = "trajectory_classes"; out["bic_by_k"] = {Lb(str(k)): St(v, len(M), 0) for k, v in bic.items()}; out["chosen_k"] = out["k"] = St(best, len(M), 0); return out

FEAT_FAMILIES = ("hba1c", "ldl", "hdl", "tg", "egfr", "sbp", "weight")
def _add_features():
    """per-person trajectory features over the six years after baseline, usable inside `where`: <family>_n6, <family>_mean6, <family>_sd6 (>=4 values), <family>_slope6 (raw units per year), <family>_pslope6 (percentile points per year)."""
    P = person()
    if "hba1c_sd6" in P.columns: return
    fn = T2 + ("traj_feats.parquet" if _tb.FOLD == "ALL" else f"traj_feats_{_tb.FOLD}.parquet")   # features are recomputed inside each fold: percentile references never cross folds
    if os.path.exists(fn): F = pd.read_parquet(fn)
    else:
        F = pd.DataFrame({"eid": P.eid.values})
        for f in FEAT_FAMILIES:
            s_, _ = _person_stats(f, P, "baseline", (0, 6), min_n=1); F[f + "_n6"] = F.eid.map(s_.n).fillna(0).values; F[f + "_mean6"] = F.eid.map(s_["mean"]).values; F[f + "_sd6"] = F.eid.map(s_.sd.where(s_.n >= 4)).values
            F[f + "_slope6"] = F.eid.map(_slope_table(f, P, "baseline", (0, 6)).slope).values; F[f + "_pslope6"] = F.eid.map(_slope_table(f, P, "baseline", (0, 6), relative_ref="all").slope).values
        F.to_parquet(fn, index=False); os.chmod(fn, 0o600)
    F = F.set_index("eid").reindex(P.eid.values)
    for c in F.columns: P[c] = F[c].values
_add_features()
def _add_history():
    """history flags usable inside `where`: h_<condition> = 1 if the condition was recorded in hospital before baseline (every hospital-record condition name)."""
    P = person()
    if "h_gout" in P.columns: return
    X = dx().reindex(P.eid.values); H = pd.DataFrame({("h_" + c[2:]): (X[c].values <= 0).astype("int8") for c in X.columns}, index=P.index); _tb._C["p"] = pd.concat([P, H], axis=1)
_add_history()
def mean_difference(where, var, high, low):
    """Mean of a person-level variable (baseline value, trajectory feature, ...) in two strata (each a where-expression). `difference` is standardised for age (5-year bands) and sex
    (stratum-specific differences weighted by the size of the `high` stratum); also in SD units of the variable in the population, plus the crude means."""
    if isinstance(var, (list, tuple)):
        rs = [mean_difference(where, v, high, low) for v in var]; return dict(tool="mean_difference", results=sorted([r for r in rs if not r.get("error")], key=lambda r: -abs(r["difference_sd"] or 0)), not_estimable=[v for v, r in zip(var, rs) if r.get("error")])
    DG.var(var); d = _pop(where); x = pd.to_numeric(d[var], errors="coerce").values.astype(float); ok = np.isfinite(x); g1 = _ev(d, high) & ok; g0 = _ev(d, low) & ok & ~g1; n1, n0 = int(g1.sum()), int(g0.sum())
    if n1 < 30 or n0 < 30: return dict(tool="mean_difference", error="fewer than 30 people with the variable in a stratum", n_high=Cn(n1) if n1 >= MIN_N else None, n_low=Cn(n0) if n0 >= MIN_N else None)
    reg(d.eid.values[g1], where, high); reg(d.eid.values[g0], where, low); nn = n1 + n0; pr = [n1, n0]
    sdp = float(np.nanstd(x)); st = _strata(d); m = g1 | g0; T = pd.DataFrame({"x": x[m], "g": g1[m].astype(int), "s": st[m]}).groupby(["s", "g"]).x.agg(["mean", "var", "count"]).unstack("g")
    T = T[(T[("count", 0)] >= 5) & (T[("count", 1)] >= 5)]
    if not len(T) or sdp == 0: return dict(tool="mean_difference", error="no age-sex stratum with both groups")
    w = T[("count", 1)].values.astype(float); ds = (T[("mean", 1)] - T[("mean", 0)]).values; vs = (T[("var", 1)] / T[("count", 1)] + T[("var", 0)] / T[("count", 0)]).values; diff = float((w * ds).sum() / w.sum()); se = float(np.sqrt((w ** 2 * vs).sum()) / w.sum())
    return dict(tool="mean_difference", var=var, n_high=Cn(n1), n_low=Cn(n0), mean_high=St(x[g1].mean(), n1), mean_low=St(x[g0].mean(), n0), difference=St(diff, nn, parts=pr), ci95=[St(diff - 1.96 * se, nn, parts=pr), St(diff + 1.96 * se, nn, parts=pr)], se=St(se, nn, 5, parts=pr),
                difference_sd=St(diff / sdp, nn, parts=pr), se_sd=St(se / sdp, nn, 5, parts=pr), note="difference = high minus low, standardised for age band and sex; mean_high / mean_low are crude")
# ================================================================== v4: target genetics, mediation, active-comparator new users (questions on mechanism, targets, repurposing, subtypes)
G_OUTCOMES = ("ischaemic_heart_disease", "myocardial_infarction", "ischaemic_stroke", "peripheral_artery_disease", "aortic_stenosis", "heart_failure", "atrial_fibrillation", "venous_thromboembolism", "type2_diabetes",
              "chronic_kidney_disease", "gout", "fatty_liver", "cirrhosis", "gallstones", "dementia", "hypertension", "osteoarthritis", "sleep_apnoea", "any_cancer", "asthma", "rheumatoid_arthritis", "depression")
G_BIOMARKERS = ("ldl", "hdl", "tg", "apob", "lpa", "crp", "hba1c", "egfr", "bmi", "sbp")
def _ols1(y, X):
    X = np.column_stack([np.ones(len(y)), X]); b = np.linalg.lstsq(X, y, rcond=None)[0]; r = y - X @ b; cov = (r @ r / (len(y) - X.shape[1])) * np.linalg.inv(X.T @ X); return float(b[1]), float(np.sqrt(cov[1, 1]))
def _logit1(y, X):
    import statsmodels.api as sm
    r = sm.Logit(y, sm.add_constant(X)).fit(disp=0, maxiter=60); return float(np.asarray(r.params)[1]), float(np.asarray(r.bse)[1])
def genetic_effect(variant, where="all", biomarkers=G_BIOMARKERS, outcomes=G_OUTCOMES, scale_by=None, pcs=4):
    """Drug-target genetics for one genotyped variant (rsid): what lifelong carriage of each extra copy of the counted allele does.
    biomarkers: per-allele difference in each baseline biomarker (linear regression on allele count, adjusted for age, sex and 4 ancestry components).
    outcomes: per-allele odds ratio of EVER having each hospital-record condition, before or after baseline (logistic regression, same adjustment); germline genotype precedes all of them.
    scale_by=<biomarker>: also rescales every odds ratio to 'per 1 unit HIGHER of that biomarker when the change is produced by this variant' (ratio estimate, delta-method interval);
    for the effect of LOWERING the biomarker by one unit take the reciprocal."""
    d = _pop(where); col = variant if str(variant).startswith("g_") else "g_" + str(variant)
    if col not in d.columns: return dict(tool="genetic_effect", error="unknown variant; use an rsid from the genotype list")
    g = pd.to_numeric(d[col], errors="coerce").values.astype(float); C = np.column_stack([d.age.values, d.male.values] + [d[f"pc{i}"].values for i in range(1, pcs + 1)]).astype(float); ok = np.isfinite(g) & np.isfinite(C).all(1)
    if ok.sum() < 1000: return dict(tool="genetic_effect", error="fewer than 1,000 genotyped people in this population")
    C = C[:, [j for j in range(C.shape[1]) if np.nanstd(C[ok, j]) > 0]]   # a covariate that is constant in this population (e.g. sex inside one sex) is dropped
    if np.nanstd(g[ok]) == 0: return dict(tool="genetic_effect", error="no variation in genotype in this population")
    nn = reg(d.eid.values[ok], where); minor = (g > 0) if np.nanmean(g[ok]) <= 1 else (g < 2)          # carriers of the rarer allele
    out = dict(tool="genetic_effect", variant=Lb(col[2:]), where=where, n=Cn(nn), counted_allele_frequency=St(g[ok].mean() / 2, nn, 4), adjusted_for="age, sex, 4 ancestry components", biomarkers=[], outcomes=[]); bsc = None
    for v in biomarkers:
        DG.var(v); y = pd.to_numeric(d[v], errors="coerce").values.astype(float); m = ok & np.isfinite(y); nm = int(m.sum()); kc = int(minor[m].sum())
        if nm < 500 or min(kc, nm - kc) < MIN_N: continue          # carriers and non-carriers of the rarer allele must each number MIN_N
        try: b, se = _ols1(y[m], np.column_stack([g[m], C[m]]))
        except Exception: continue
        sd = np.nanstd(y[m]); out["biomarkers"].append(dict(biomarker=v, n=Cn(nm), per_allele=St(b, nm, 4), ci95=[St(b - 1.96 * se, nm, 4), St(b + 1.96 * se, nm, 4)], per_allele_sd=St(b / sd, nm, 4), se=St(se, nm, 5), se_sd=St(se / sd, nm, 5)))
        if v == scale_by: bsc = (b, se)
    X = dx().reindex(d.eid.values)
    for oc in outcomes:
        if "t_" + oc not in X.columns: continue
        y = X["t_" + oc].notna().values.astype(float); cases = int(y[ok].sum()); yc = (y == 1) & ok; yn = (y == 0) & ok
        if cases < 50: continue
        pr = [int((minor & yc).sum()), int((~minor & yc).sum()), int((minor & yn).sum()), int((~minor & yn).sum())]        # the four cells carrier x case
        if min(pr) < MIN_N: continue
        try: b, se = _logit1(y[ok], np.column_stack([g[ok], C[ok]]))
        except Exception: continue
        row = dict(disease=oc, cases=Cn(cases), or_per_allele=St(np.exp(b), nn, parts=pr), ci95=[St(np.exp(b - 1.96 * se), nn, parts=pr), St(np.exp(b + 1.96 * se), nn, parts=pr)], se_log=St(se, nn, 5, parts=pr), z=St(b / se, nn, 2, parts=pr))
        if bsc and abs(bsc[0]) > 0:
            w = b / bsc[0]; sw = float(np.sqrt(se ** 2 / bsc[0] ** 2 + b ** 2 * bsc[1] ** 2 / bsc[0] ** 4))
            if np.isfinite(w) and np.isfinite(sw) and abs(w) + 1.96 * sw < 20: row.update(or_per_unit_higher=St(np.exp(w), nn, parts=pr), per_unit_ci95=sorted([St(np.exp(w - 1.96 * sw), nn, parts=pr), St(np.exp(w + 1.96 * sw), nn, parts=pr)]), se_log_per_unit=St(sw, nn, 4, parts=pr))
        out["outcomes"].append(row)
    out["outcomes"] = sorted(out["outcomes"], key=lambda r: -abs(r["z"] or 0))
    if scale_by: out["scaled_by"] = Lb(scale_by)
    return out
def attenuation(where, outcome, exposure, mediators, adjust=("age", "male"), landmark=0, max_n=150000):
    """How much of an association is statistically explained by candidate mechanisms. Cox hazard ratio of `exposure` (a 0/1 expression) for `outcome`, adjusted for `adjust`;
    then the same model with each mediator added alone, and with all of them: percentage attenuation of the log hazard ratio = 100 * (1 - log HR_with_mediator / log HR_base).
    All models use the same people (complete data on every mediator). A descriptive decomposition, not proof of mediation."""
    d = _pop(where)
    if len(d) > max_n: d = d.sample(max_n, random_state=0)
    Tm, E, ok = _tte(d, outcome, np.full(len(d), float(landmark)) if landmark else None); x = _val(d, exposure); adjust = _names(adjust, [str(exposure).strip()]); mediators = _names(mediators, adjust); [DG.var(a) for a in adjust]
    A = np.column_stack([pd.to_numeric(d[a], errors="coerce").astype(float).values for a in adjust]); M = {m: _val(d, m) for m in mediators}
    keep = ok & np.isfinite(x) & np.isfinite(A).all(1)
    for v in M.values(): keep &= np.isfinite(v)
    A = A[:, [j for j in range(A.shape[1]) if np.nanstd(A[keep, j]) > 0]]   # an adjustment variable that is constant in this population (e.g. sex inside one sex) is dropped
    n, ev, n1 = int(keep.sum()), int(E[keep].sum()), int((x[keep] == 1).sum()); e1 = int(E[keep & (x == 1)].sum())
    if ev < 50 or n1 < 50 or e1 < MIN_EV: return dict(tool="attenuation", error="too few events or exposed people with complete data", n=Cn(n) if n >= MIN_N else None)
    reg(d.eid.values[keep & (x == 1)], where, exposure); pr = [n1, n - n1, e1, ev - e1]
    def fit(extra):
        b, se = _phreg(Tm[keep], E[keep], np.column_stack([x, A] + extra)[keep]); return float(b[0]), float(se[0])
    b0, s0 = fit([]); out = dict(tool="attenuation", where=where, outcome=outcome, exposure=exposure, n=Cn(n), n_exposed=Cn(n1), events=Cn(ev), events_exposed=Cn(e1), adjusted_for=list(adjust),
                                 hr_base=St(np.exp(b0), n, parts=pr), ci95=[St(np.exp(b0 - 1.96 * s0), n, parts=pr), St(np.exp(b0 + 1.96 * s0), n, parts=pr)], mediators=[])
    for m, v in M.items():
        b, se = fit([v]); out["mediators"].append(dict(mediator=m, hr_adjusted=St(np.exp(b), n, parts=pr), ci95=[St(np.exp(b - 1.96 * se), n, parts=pr), St(np.exp(b + 1.96 * se), n, parts=pr)], pct_attenuation=St(100 * (1 - b / b0), n, 1, parts=pr)))
    out["mediators"] = sorted(out["mediators"], key=lambda r: -(r["pct_attenuation"] or 0))
    if len(M) > 1: b, se = fit(list(M.values())); out["all_mediators"] = dict(hr_adjusted=St(np.exp(b), n, parts=pr), pct_attenuation=St(100 * (1 - b / b0), n, 1, parts=pr))
    return out
def new_user_compare(class_a, class_b, outcome, where="all", adjust=("bmi", "sbp", "cur", "dm", "ascvd")):
    """Active-comparator new-user comparison (a simple target-trial emulation): people whose FIRST prescription of class_a comes after the baseline visit and who had not started class_b before it
    (or within 30 days), versus the mirror group for class_b. Follow-up starts at that first prescription; people who already had the outcome are excluded. Cox hazard ratio a vs b
    adjusted for age at start, sex and the baseline covariates in `adjust`; crude rates per 1000 person-years. Confounding by indication remains possible."""
    adjust = _names(adjust, ("age", "male")); Pw = _pop(where); [DG.var(c) for c in adjust]; r = rxidx(); a = r[r.cls == class_a][["eid", "idx"]]; b = r[r.cls == class_b][["eid", "idx"]]
    if len(a) < MIN_N or len(b) < MIN_N: return dict(tool="new_user_compare", error="unknown drug class or too few starters")
    m = a.merge(b, on="eid", how="outer", suffixes=("_a", "_b")); sa = m[m.idx_a.notna() & (m.idx_b.isna() | (m.idx_b > m.idx_a + 30))].assign(g=1.0, idx=lambda z: z.idx_a); sb = m[m.idx_b.notna() & (m.idx_a.isna() | (m.idx_a > m.idx_b + 30))].assign(g=0.0, idx=lambda z: z.idx_b)
    s = pd.concat([sa, sb])[["eid", "g", "idx"]].merge(Pw, on="eid"); s["o"] = (s.idx - s.day_0) / 365.25; s = s[(s.o >= 0) & (s.o < s.fu)].reset_index(drop=True)
    Tm, E, ok = _tte(s, outcome, s.o.values); X = np.column_stack([s.g.values, (s.age + s.o).values, s.male.values] + [pd.to_numeric(s[c], errors="coerce").astype(float).values for c in adjust]); keep = ok & np.isfinite(X).all(1)
    used = [i for i in range(X.shape[1]) if i == 0 or np.nanstd(X[keep, i]) > 0]; adjust = [c for j, c in enumerate(adjust) if j + 3 in used]; X = X[:, used]   # a covariate that is constant in this population is dropped
    ga, gb = keep & (s.g.values == 1), keep & (s.g.values == 0); na, nb, ea, eb = int(ga.sum()), int(gb.sum()), int(E[ga].sum()), int(E[gb].sum()); out = dict(tool="new_user_compare", class_a=class_a, class_b=class_b, outcome=outcome, where=where, n_a=Cn(na) if na >= MIN_N else None, n_b=Cn(nb) if nb >= MIN_N else None)
    if ea < MIN_EV or eb < MIN_EV: out["error"] = Lb(f"fewer than {MIN_EV} events in a group"); return out
    reg(s.eid.values[ga], where); reg(s.eid.values[gb], where); nn = na + nb; pr = [na, nb, ea, eb]
    bb, se = _phreg(Tm[keep], E[keep], X[keep]); out.update(events_a=Cn(ea), events_b=Cn(eb), rate_a_per_1000py=Rt(ea, Tm[ga].sum(), na), rate_b_per_1000py=Rt(eb, Tm[gb].sum(), nb),
                                                              hr_a_vs_b=St(np.exp(bb[0]), nn, parts=pr), ci95=[St(np.exp(bb[0] - 1.96 * se[0]), nn, parts=pr), St(np.exp(bb[0] + 1.96 * se[0]), nn, parts=pr)], se_log=St(se[0], nn, 4, parts=pr), adjusted_for=Lb(["age at start", "sex"] + list(adjust)), median_followup_years=Qt(float(np.median(Tm[keep])), .5, nn, 1))
    return out
# ================================================================== v5: clinical prediction — how well an event can be predicted, in whom, and whether a model travels (2026-11-19)
def _auc_parts(y, s):
    """AUC of score s for a 0/1 outcome and the DeLong components (one per case, one per non-case), from mid-ranks."""
    from scipy.stats import rankdata
    y = np.asarray(y, bool); x, z = s[y], s[~y]; m, n = len(x), len(z); r = rankdata(np.concatenate([x, z])); v10 = (r[:m] - rankdata(x)) / n; v01 = 1 - (r[m:] - rankdata(z)) / m; return float(v10.mean()), v10, v01
def _delong(y, s1, s2=None):
    """(AUC, se) of s1; with s2 also (AUC, se) of s2 and (difference s1 - s2, its se) in the same people."""
    a1, v10, v01 = _auc_parts(y, s1); m, n = len(v10), len(v01); se1 = float(np.sqrt(v10.var(ddof=1) / m + v01.var(ddof=1) / n))
    if s2 is None: return a1, se1
    a2, w10, w01 = _auc_parts(y, s2); return a1, se1, a2, float(np.sqrt(w10.var(ddof=1) / m + w01.var(ddof=1) / n)), a1 - a2, float(np.sqrt((v10 - w10).var(ddof=1) / m + (v01 - w01).var(ddof=1) / n))
def _label(d, outcome, horizon):
    """1 = the event happens within `horizon` years of baseline, among people free of it at baseline; people whose follow-up ends earlier without the event are left out."""
    Tm, E, ok = _tte(d, outcome); y = (E == 1) & (Tm <= horizon); return y.astype(float), ok & (y | (Tm >= horizon))
def _fit_logit(X, y):
    import statsmodels.api as sm
    mu, sd = X.mean(0), X.std(0); use = sd > 0; b = np.asarray(sm.Logit(y, sm.add_constant((X[:, use] - mu[use]) / sd[use])).fit(disp=0, maxiter=100).params); return lambda Z: 1 / (1 + np.exp(-(b[0] + ((Z[:, use] - mu[use]) / sd[use]) @ b[1:])))
def _oof(X, y):
    """out-of-sample predicted risk: the people are split in two halves and each half is predicted by the model fitted on the other."""
    a = np.zeros(len(y), bool); a[np.random.default_rng(0).permutation(len(y))[: len(y) // 2]] = True; p = np.empty(len(y)); p[~a] = _fit_logit(X[a], y[a])(X[~a]); p[a] = _fit_logit(X[~a], y[~a])(X[a]); return p
def _design(d, names): return np.column_stack([pd.to_numeric(d[v], errors="coerce").values.astype(float) for v in names])
def prediction(where, outcome, predictors, base=("age", "male"), horizon=10, compare=None):
    """How well can an event be predicted? Among people free of `outcome` at baseline, a logistic model for having it within `horizon` years is fitted on `base` (default age and sex) and on
    base + `predictors` (a list of baseline variables). Risks are predicted out of sample (two halves, each predicted by the model fitted on the other). Returns the AUC (C statistic) of both models with
    standard errors, the gain from the predictors with its standard error, and observed versus predicted risk by fifth of predicted risk. compare = a second list of predictors: also the AUC of
    base + compare and the difference between the two extended models (same people, paired standard error)."""
    base = _names(base); predictors = _names(predictors, base); compare = _names(compare, base); names = list(dict.fromkeys(base + predictors + compare)); [DG.var(v) for v in names]
    if horizon != int(horizon) or not 1 <= horizon <= 15: raise Refused("horizon must be a whole number of years between 1 and 15")
    d = _pop(where); y, known = _label(d, outcome, horizon); X = _design(d, names); keep = known & np.isfinite(X).all(1); n, ev = int(keep.sum()), int(y[keep].sum())
    if ev < 100 or n - ev < 100: return dict(tool="prediction", error="fewer than 100 people with the event (or without it) and complete predictors", n=Cn(n) if n >= MIN_N else None)
    reg(d.eid.values[keep], where); X, y = X[keep], y[keep]; pr = [ev, n - ev]; col = lambda vs: [names.index(v) for v in vs]
    pb = _oof(X[:, col(base)], y) if base else np.full(n, y.mean()); pm = _oof(X[:, col(list(dict.fromkeys(base + predictors)))], y); am, sm_, ab, sb, dg, sg = _delong(y, pm, pb)
    out = dict(tool="prediction", where=where, outcome=outcome, horizon=horizon, base=base, predictors=predictors, n=Cn(n), events=Cn(ev), auc_base=St(ab, n, 4, parts=pr), se_base=St(sb, n, 4, parts=pr), auc_model=St(am, n, 4, parts=pr), se_model=St(sm_, n, 4, parts=pr),
               gain=St(dg, n, 4, parts=pr), se_gain=St(sg, n, 4, parts=pr), note="AUC from out-of-sample risks; gain = auc_model - auc_base in the same people")
    if compare:
        pc = _oof(X[:, col(list(dict.fromkeys(base + compare)))], y); _, _, ac, sc, dd, sd_ = _delong(y, pm, pc); out.update(compare=compare, auc_compare=St(ac, n, 4, parts=pr), se_compare=St(sc, n, 4, parts=pr), difference_model_minus_compare=St(dd, n, 4, parts=pr), se_difference=St(sd_, n, 4, parts=pr))
    q = np.searchsorted(np.quantile(pm, [.2, .4, .6, .8]), pm, side="right"); out["calibration_by_fifth_of_predicted_risk"] = [dict(fifth=Lb(j + 1), n=Cn(int((q == j).sum())), predicted_pct=St(100 * pm[q == j].mean(), int((q == j).sum()), 2), observed_pct=Pc(int(y[q == j].sum()), int((q == j).sum()))) for j in range(5)]
    return out
def calibration(where_fit, where_apply, outcome, predictors=("age", "male"), horizon=10):
    """Does a risk model travel? A logistic model for `outcome` within `horizon` years is fitted on `predictors` in the population `where_fit` and applied UNCHANGED to the population `where_apply`
    (people who belong to both are taken out of the fitting population). In the second population it returns the observed and the expected number of events, their ratio (above 1 = the model predicts too few
    events there, below 1 = too many) with a 95% interval and se_log, the AUC with its standard error, and the calibration slope."""
    import statsmodels.api as sm
    names = _names(predictors); [DG.var(v) for v in names]
    if horizon != int(horizon) or not 1 <= horizon <= 15: raise Refused("horizon must be a whole number of years between 1 and 15")
    B = person(); y, known = _label(B, outcome, horizon); X = _design(B, names); ok = known & np.isfinite(X).all(1); ma = _ev(B, where_apply) & ok; mf = _ev(B, where_fit) & ok & ~ma
    nf, ef, na, ea = int(mf.sum()), int(y[mf].sum()), int(ma.sum()), int(y[ma].sum())
    if min(ef, nf - ef, ea, na - ea) < 100: return dict(tool="calibration", error="fewer than 100 people with the event (or without it) in one of the two populations", n_fit=Cn(nf) if nf >= MIN_N else None, n_apply=Cn(na) if na >= MIN_N else None)
    reg(B.eid.values[mf], where_fit); reg(B.eid.values[ma], where_apply); p = _fit_logit(X[mf], y[mf])(X[ma]); ya = y[ma]; ex = float(p.sum()); oe = DG.rc(ea) / ex; sl = float(np.sqrt((1 - ea / na) / ea)); pr = [ea, na - ea]
    auc, sa = _delong(ya, p); lp = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9))); r = sm.Logit(ya, sm.add_constant(lp)).fit(disp=0, maxiter=100)
    return dict(tool="calibration", where_fit=where_fit, where_apply=where_apply, outcome=outcome, horizon=horizon, predictors=names, n_fit=Cn(nf), events_fit=Cn(ef), n_apply=Cn(na), observed_events=Cn(ea), expected_events=St(ex, na, 1, parts=pr),
                observed_over_expected=St(oe, na, 3, parts=pr), ci95=[St(oe * np.exp(-1.96 * sl), na, 3, parts=pr), St(oe * np.exp(1.96 * sl), na, 3, parts=pr)], se_log=St(sl, na, 4, parts=pr), auc=St(auc, na, 4, parts=pr), se_auc=St(sa, na, 4, parts=pr),
                calibration_slope=St(np.asarray(r.params)[1], na, 3, parts=pr), se_slope=St(np.asarray(r.bse)[1], na, 3, parts=pr), note="observed_over_expected above 1: more events than the model predicts in the second population")
TOOLS = dict(_tb.TOOLS); TOOLS.update({"km": km, "cox": cox, "competing_risk": competing_risk, "rmst": rmst, "incidence_rate": incidence_rate, "landmark_cox": landmark_cox, "disease_after": disease_after, "comorbidity_contrast": comorbidity_contrast,
              "disease_order": disease_order, "event_study": event_study, "drug_scan": drug_scan, "biomarker_scan": biomarker_scan, "persistence": persistence, "time_to_target": time_to_target, "drug_use": drug_use, "mixed_model": mixed_model,
              "mean_difference": mean_difference, "genetic_effect": genetic_effect, "attenuation": attenuation, "new_user_compare": new_user_compare, "variability": variability, "time_in_range": time_in_range, "cumulative_exposure": cumulative_exposure, "pre_event": pre_event, "trajectory_classes": trajectory_classes,
              "prediction": prediction, "calibration": calibration})
DG.learn(os.path.abspath(__file__), names=list(diseases()) + [str(c) for c in rxidx().cls.unique()] + list(PERSON_OC))
DG.install(globals(), TOOLS)          # every public tool, old and new, is now its gated version
def call(name, args): return DG.call(TOOLS, name, args)
