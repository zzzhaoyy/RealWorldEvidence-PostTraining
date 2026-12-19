#!/usr/bin/env python3
"""RWE-Q frames for UK Biobank (2026-11-16). Two person-level tables, mode 600, in Autism/cohort_tables/ukb_cvd/:
  rweq_base.parquet : everyone at the assessment-centre visit (baseline), outcomes over follow-up
  rweq_rx.parquet   : new users of a drug class in primary care whose first script is AFTER the visit, with the biomarker before, at 2-12 months and at 1-3 years
Column meanings are in DATA_CARD (data_card.py). Outcomes: mace = acute MI (I21-I23), ischaemic stroke (I63/I64) or cardiovascular death."""
import pandas as pd, numpy as np, os
E = "/path/to/cohort_tables/"; D = E + "ukb_cvd/"
A = pd.read_parquet(D + "analysis.parquet"); A = A[A.fu > 0].copy()
b = pd.read_parquet(E + "ukb_fields/baseline.parquet", columns=["eid", "day_0"]); b["eid"] = b.eid.astype(int); A = A.merge(b, on="eid")
for c in [c for c in A.columns if c.startswith("t_")]: A.loc[(A[c] <= 0) | (A[c].abs() > 200), c] = np.nan
B = pd.DataFrame({"eid": A.eid, "day_0": A.day_0, "fu": A.fu, "age": A.age, "male": A.sex.astype(int), "cur": (A.smoking == 2).astype(int), "bmi": A.bmi, "sbp": A.sbp, "ldl": A.ldl, "hdl": A.hdl, "tg": A.tg,
    "hba1c": A.hba1c, "egfr": A.egfr, "uacr": A.uacr, "crp": A.crp0, "lpa": A.lpa0, "apob": A.apob, "statin": A.statin, "bpmed": A.bpmed,
    "dm": (A.p_t2d_dx | A.sr_dm | (A.hba1c >= 48)).astype(int), "ascvd": A.p_ascvd.astype(int), "mi": A.p_mi.astype(int), "stroke": A.p_isch_stroke.astype(int), "pad": A.p_pad.astype(int),
    "chd": A.p_chd.astype(int), "hf": A.p_hf.astype(int), "af": A.p_af.astype(int), "cancer": A.p_cancer.astype(int), "recent_event": A.qual.astype(int)})
B["ckd"] = (((B.egfr >= 15) & (B.egfr < 60)) | ((B.uacr >= 200) & (B.egfr >= 60))).astype(int)
z = (A.prs_cad - A.prs_cad.mean()) / A.prs_cad.std(); B["prs"] = z.values; B["prs_top"] = (z >= z.quantile(2 / 3)).astype(float).values; B.loc[z.isna().values, "prs_top"] = np.nan
def tte(t, death=None):
    t = t.copy()
    if death is not None: t = np.fmin(t, np.where(death, A.fu, np.nan))
    e = (t <= A.fu) & np.isfinite(t); return np.where(e, t, A.fu), e.astype(int)
A["noncv"] = A.dead & ~A.cvdeath
OC = {"mace": tte(np.fmin(A.t_mi, A.t_isch_stroke).values, A.cvdeath.values), "mi": tte(A.t_mi.values), "stroke": tte(A.t_isch_stroke.values), "hf": tte(A.t_hf.values), "as": tte(A.t_as.values),
      "revasc": tte(A.t_revasc.values), "af": tte(A.t_af.values), "cvdeath": tte(np.full(len(A), np.nan), A.cvdeath.values), "noncvdeath": tte(np.full(len(A), np.nan), A.noncv.values), "death": tte(np.full(len(A), np.nan), A.dead.values)}
for k, (t, e) in OC.items(): B["T_" + k] = t; B["E_" + k] = e
for k, p in (("hf", "hf"), ("as", None), ("af", "af")):   # first-ever outcomes: people with the condition at baseline are not at risk
    if p: B.loc[B[p] == 1, ["T_" + k]] = np.nan
B.loc[A.p_as.values, "T_as"] = np.nan
B.to_parquet(D + "rweq_base.parquet", index=False); os.chmod(D + "rweq_base.parquet", 0o600); print("base", B.shape)
# ---------------- new-user frames
rx = pd.read_parquet(E + "rx.parquet").merge(pd.read_parquet(E + "ingredients.parquet")[["ingredient_id", "name"]], on="ingredient_id"); rx["name"] = rx.name.str.lower()
span = pd.read_parquet(E + "rx_span.parquet"); labs = pd.read_parquet(E + "ukb_fields/gp_labs_clean.parquet")
CL = {"statin": (["simvastatin", "atorvastatin", "rosuvastatin", "pravastatin", "fluvastatin"], "ldl"),
      "glucose": (["metformin", "gliclazide", "glimepiride", "glipizide", "glibenclamide", "tolbutamide", "sitagliptin", "linagliptin", "vildagliptin", "saxagliptin", "alogliptin", "pioglitazone", "rosiglitazone"], "hba1c"),
      "bp": (["ramipril", "lisinopril", "perindopril", "enalapril", "losartan", "candesartan", "irbesartan", "valsartan", "amlodipine", "felodipine", "nifedipine", "lercanidipine", "bendroflumethiazide", "indapamide"], "sbp")}
cov = [c for c in B.columns if not c.startswith(("T_", "E_"))]; frames = []
for cls, (names, fam) in CL.items():
    r = rx[rx.name.isin(names)]; g = r.groupby("eid").agg(idx=("first_day", "min"), last=("last_day", "max"), scripts=("n_scripts", "sum")).reset_index().merge(span, on="eid")
    U = g[g.idx - g.first_rx_day >= 365].merge(B[cov], on="eid"); U = U[U.idx >= U.day_0].copy()
    L = labs[labs.family == fam].merge(U[["eid", "idx"]], on="eid"); L["rel"] = L.day - L.idx
    if fam == "hba1c" and L.value.median() < 20: L["value"] = (L.value - 2.15) * 10.929   # % -> mmol/mol
    base = L[(L.rel >= -365) & (L.rel <= -1)].sort_values("rel").groupby("eid").value.last().rename("base")
    post = L[(L.rel >= 60) & (L.rel <= 365)].groupby("eid").value.mean().rename("post"); late = L[(L.rel > 365) & (L.rel <= 1095)].groupby("eid").value.mean().rename("late")
    D1 = U.merge(base, on="eid").merge(post, on="eid").merge(late, on="eid", how="left"); D1["cls"] = cls
    D1["fall"] = D1.base - D1.post; D1["pct_fall"] = 100 * D1.fall / D1.base; D1["age_idx"] = D1.age + (D1.idx - D1.day_0) / 365.25; D1["idx_year"] = 1970 + D1.idx / 365.25
    D1["persist2y"] = ((D1["last"] - D1.idx) >= 730).astype(int); D1["has_late"] = D1.late.notna().astype(int)
    D1["rebound"] = np.where(D1.late.notna() & (D1.fall > 0), ((D1.base - D1.late) < 0.5 * D1.fall).astype(float), np.nan)   # lost at least half of the initial fall by years 1-3
    Am = A.set_index("eid").reindex(D1.eid.values)
    for lm, tag in ((365, "L1_"), (1095, "L3_")):
        tL = (D1.idx.values + lm - D1.day_0.values) / 365.25; fu = Am.fu.values
        mace = np.fmin(np.fmin(Am.t_mi.values, Am.t_isch_stroke.values), np.where(Am.cvdeath.values, fu, np.nan)); atrisk = (fu > tL) & ~(mace <= tL)
        for k, t in (("mace", mace), ("hf", Am.t_hf.values), ("death", np.where(Am.dead.values, fu, np.nan))):
            e = np.isfinite(t) & (t <= fu) & (t > tL); T = np.where(e, t, fu) - tL; ok = atrisk & ~(np.isfinite(t) & (t <= tL))
            D1[tag + "T_" + k] = np.where(ok, T, np.nan); D1[tag + "E_" + k] = np.where(ok, e.astype(int), 0)
    frames.append(D1.drop(columns=["first_rx_day", "last_rx_day", "last", "day_0"])); print(cls, len(D1), "late", int(D1.has_late.sum()), "rebound known", int(D1.rebound.notna().sum()))
R = pd.concat(frames, ignore_index=True); R.to_parquet(D + "rweq_rx.parquet", index=False); os.chmod(D + "rweq_rx.parquet", 0o600); print("rx", R.shape)
