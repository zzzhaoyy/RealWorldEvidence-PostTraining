#!/usr/bin/env python3
"""Toolbox data layer (UK Biobank). Writes person-level tables (mode 600) to Autism/cohort_tables/ukb_cvd/tb/:
  labs_<family>.parquet : eid, day, value, age_at (years), yr0 (years from the assessment visit)   [families from primary-care records + egfr derived from creatinine]
  rxidx.parquet         : eid, cls, idx (day of first prescription of the class, >=1 y of earlier prescribing history), last (last script day)
  person.parquet        : rweq_base + birth_day, townsend, PCs
Nothing here is an aggregate: never export these files."""
import pandas as pd, numpy as np, os
E = "/path/to/cohort_tables/"; D = E + "ukb_cvd/"; T = D + "tb/"; os.makedirs(T, exist_ok=True); os.chmod(T, 0o700)
B = pd.read_parquet(D + "rweq_base.parquet")
P = pd.read_parquet(E + "patients.parquet", columns=["eid", "birth_day"]); P["eid"] = P.eid.astype(int)
A = pd.read_parquet(D + "analysis.parquet", columns=["eid"] + [f"pc{i}" for i in range(1, 11)])
tw = pd.read_parquet(E + "ukb_fields/baseline.parquet", columns=["eid", "townsend"]); tw["eid"] = tw.eid.astype(int); tw["townsend"] = pd.to_numeric(tw.townsend, errors="coerce"); A = A.merge(tw, on="eid", how="left")
B = B.merge(P, on="eid", how="left").merge(A, on="eid", how="left"); B["dep_q"] = (pd.qcut(B.townsend, 5, labels=False) + 1) if B.townsend.notna().sum() > 1000 else np.nan   # 5 = most deprived
B.to_parquet(T + "person.parquet", index=False); os.chmod(T + "person.parquet", 0o600); print("person", B.shape)
L = pd.read_parquet(E + "ukb_fields/gp_labs_clean.parquet").merge(B[["eid", "day_0", "birth_day", "male"]], on="eid")
L["age_at"] = (L.day - L.birth_day) / 365.25; L["yr0"] = (L.day - L.day_0) / 365.25
L.loc[(L.family == "hba1c") & (L.value < 20), "value"] = (L.value - 2.15) * 10.929        # % -> mmol/mol
cr = L[L.family == "creatinine"].copy(); scr = cr.value / 88.4; fem = cr.male == 0; k = np.where(fem, 0.7, 0.9); al = np.where(fem, -0.241, -0.302)
cr["value"] = 142 * np.minimum(scr / k, 1) ** al * np.maximum(scr / k, 1) ** (-1.200) * 0.9938 ** cr.age_at * np.where(fem, 1.012, 1.0); cr["family"] = "egfr"
L = pd.concat([L, cr], ignore_index=True)
RANGE = {"hba1c": (15, 200), "ldl": (0.3, 12), "egfr": (3, 160), "sbp": (60, 260), "dbp": (30, 160), "weight": (30, 250), "bmi": (12, 80), "tc": (1, 15), "hdl": (0.2, 4), "tg": (0.2, 30), "glucose": (2, 40)}
for f, (lo, hi) in RANGE.items():
    x = L[(L.family == f) & (L.value >= lo) & (L.value <= hi) & (L.age_at >= 18)][["eid", "day", "value", "age_at", "yr0"]]
    x = x.groupby(["eid", "day"], as_index=False).agg(value=("value", "mean"), age_at=("age_at", "first"), yr0=("yr0", "first"))   # one value per person-day
    x.to_parquet(T + f"labs_{f}.parquet", index=False); os.chmod(T + f"labs_{f}.parquet", 0o600); print(f, len(x), x.eid.nunique(), flush=True)
rx = pd.read_parquet(E + "rx.parquet").merge(pd.read_parquet(E + "ingredients.parquet")[["ingredient_id", "name"]], on="ingredient_id"); rx["name"] = rx.name.str.lower(); span = pd.read_parquet(E + "rx_span.parquet")
CL = {"statin": ["simvastatin", "atorvastatin", "rosuvastatin", "pravastatin", "fluvastatin"],
      "glucose": ["metformin", "gliclazide", "glimepiride", "glipizide", "glibenclamide", "tolbutamide", "sitagliptin", "linagliptin", "vildagliptin", "saxagliptin", "alogliptin", "pioglitazone", "rosiglitazone"],
      "metformin": ["metformin"], "bp": ["ramipril", "lisinopril", "perindopril", "enalapril", "losartan", "candesartan", "irbesartan", "valsartan", "amlodipine", "felodipine", "nifedipine", "lercanidipine", "bendroflumethiazide", "indapamide"],
      "raas": ["ramipril", "lisinopril", "perindopril", "enalapril", "captopril", "losartan", "candesartan", "irbesartan", "valsartan", "telmisartan", "olmesartan"], "insulin": ["insulin glargine", "insulin aspart", "insulin detemir", "insulin lispro", "isophane insulin", "insulin"]}
out = []
for c, names in CL.items():
    g = rx[rx.name.isin(names)].groupby("eid").agg(idx=("first_day", "min"), last=("last_day", "max"), scripts=("n_scripts", "sum")).reset_index().merge(span, on="eid"); g = g[g.idx - g.first_rx_day >= 365]; g["cls"] = c
    out.append(g[["eid", "cls", "idx", "last", "scripts"]]); print(c, len(g))
pd.concat(out).to_parquet(T + "rxidx.parquet", index=False); os.chmod(T + "rxidx.parquet", 0o600)
