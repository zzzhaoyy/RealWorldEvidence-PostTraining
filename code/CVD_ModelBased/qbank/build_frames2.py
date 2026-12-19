#!/usr/bin/env python3
"""RWE-Q frames v2 (2026-11-16): adds to the baseline frame and the new-user frame
  (1) comorbidity: 30 chronic conditions before baseline (c_*) and first occurrence after baseline for 8 of them (T_/E_ columns)
  (2) drug history from primary-care prescriptions (GP subset, gp==1): on_<class> at baseline, statin_years, n_drugs
  (3) lab trajectories from primary-care labs: HbA1c / eGFR slopes over the 6 years after baseline, weight change, and outcomes from a 6-year landmark (L6_)
  (4) genotypes: ALT dosage at drug-target / cardiometabolic variants (g_<rsid>), from extract_genotypes.py
Overwrites rweq_base.parquet / rweq_rx.parquet with supersets of the v1 columns."""
import pandas as pd, numpy as np, glob, os, re
E = "/path/to/cohort_tables/"; D = E + "ukb_cvd/"
B = pd.read_parquet(D + "rweq_base.parquet"); B = B[[c for c in B.columns if not c.startswith(("c_", "on_", "g_", "L6_")) and c not in ("gp", "statin_years", "n_drugs", "hba1c_slope", "egfr_slope", "wt_change", "n_hba1c", "T_dementia")]]
# ---- (1) comorbidity
cols = None; parts = []
for p in sorted(glob.glob(D + "part*.parquet")):
    if cols is None:
        import pyarrow.parquet as pq; names = pq.read_schema(p).names; cols = ["eid", "53-0.0"] + [c for c in names if c.startswith(("41270-", "41280-"))]
    parts.append(pd.read_parquet(p, columns=cols))
df = pd.concat(parts, ignore_index=True).replace("", np.nan); df["eid"] = df.eid.astype(int); t0 = pd.to_datetime(df["53-0.0"], errors="coerce")
out = []
for c in [c for c in df.columns if c.startswith("41270-")]:
    s = df[c]; m = s.notna(); out.append(pd.DataFrame({"eid": df.eid[m].values, "code": s[m].values, "date": pd.to_datetime(df[c.replace("41270", "41280")][m], errors="coerce").values}))
icd = pd.concat(out, ignore_index=True).merge(pd.DataFrame({"eid": df.eid, "b": t0}), on="eid"); del df, parts
CON = {"depression": r"^(F32|F33)", "anxiety": r"^F41", "copd": r"^J44", "asthma": r"^J45", "osa": r"^G473", "gout": r"^M10", "ra": r"^(M05|M06)", "psoriasis": r"^L40", "ibd": r"^(K50|K51)", "nafld": r"^(K760|K758)",
       "hypothyroid": r"^E03", "obesity_dx": r"^E66", "htn": r"^(I10|I11|I12|I13|I15)", "dementia": r"^(F00|F01|F02|F03|G30)", "osteoporosis": r"^(M80|M81)", "migraine": r"^G43", "epilepsy": r"^G40",
       "parkinson": r"^G20", "vte": r"^(I26|I80|I81|I82)", "anaemia": r"^(D50|D51|D52|D53|D64)", "lipid_dx": r"^E78", "t1d": r"^E10", "t2d_dx": r"^E11", "ckd_dx": r"^N18", "osteoarthritis": r"^(M15|M16|M17|M19)",
       "gord": r"^K21", "alcohol": r"^(F10|K70)", "valve": r"^(I34|I35)", "cancer_dx": r"^C(?!44)", "sleep_insomnia": r"^(G470|F510)"}
INC = ["dementia", "depression", "copd", "ckd_dx", "t2d_dx", "cancer_dx", "vte", "gout"]
fu = B.set_index("eid").fu
for k, pat in CON.items():
    t = icd[icd.code.str.match(pat)]; prev = set(t[t.date <= t.b].eid); B["c_" + k] = B.eid.isin(prev).astype(int)
    if k in INC:
        a = t[t.date > t.b].copy(); a["yrs"] = (a.date - a.b).dt.days / 365.25; first = a.groupby("eid").yrs.min(); tt = B.eid.map(first); e = tt.notna() & (tt <= B.fu)
        nm = k.replace("_dx", ""); B["T_" + nm] = np.where(B["c_" + k] == 1, np.nan, np.where(e, tt, B.fu)); B["E_" + nm] = e.astype(int)
B["n_comorb"] = B[["c_" + k for k in CON]].sum(axis=1)
print("comorbidity done", flush=True)
# ---- (2) drug history
rx = pd.read_parquet(E + "rx.parquet").merge(pd.read_parquet(E + "ingredients.parquet")[["ingredient_id", "name"]], on="ingredient_id"); rx["name"] = rx.name.str.lower()
rx = rx.merge(B[["eid", "day_0"]], on="eid"); span = pd.read_parquet(E + "rx_span.parquet").merge(B[["eid", "day_0"]], on="eid")
gp_ok = set(span[(span.first_rx_day <= span.day_0 - 365) & (span.last_rx_day >= span.day_0)].eid); B["gp"] = B.eid.isin(gp_ok).astype(int)   # GP prescription record covering the year before baseline
DR = {"statin": ["simvastatin", "atorvastatin", "rosuvastatin", "pravastatin", "fluvastatin"], "metformin": ["metformin"], "sulfonylurea": ["gliclazide", "glimepiride", "glipizide", "glibenclamide", "tolbutamide"],
      "raas": ["ramipril", "lisinopril", "perindopril", "enalapril", "captopril", "losartan", "candesartan", "irbesartan", "valsartan", "telmisartan", "olmesartan"], "ccb": ["amlodipine", "felodipine", "nifedipine", "lercanidipine", "diltiazem"],
      "bblocker": ["atenolol", "bisoprolol", "metoprolol", "propranolol", "carvedilol", "nebivolol"], "thiazide": ["bendroflumethiazide", "indapamide"], "loop": ["furosemide", "bumetanide"], "aspirin": ["aspirin"],
      "clopidogrel": ["clopidogrel"], "warfarin": ["warfarin"], "ppi": ["omeprazole", "lansoprazole", "esomeprazole", "pantoprazole", "rabeprazole"], "nsaid": ["ibuprofen", "diclofenac", "naproxen", "meloxicam", "celecoxib", "etoricoxib"],
      "ssri": ["citalopram", "sertraline", "fluoxetine", "paroxetine", "escitalopram"], "levothyroxine": ["levothyroxine"], "allopurinol": ["allopurinol"], "steroid": ["prednisolone"], "ezetimibe": ["ezetimibe"], "nitrate": ["isosorbide mononitrate", "glyceryl trinitrate"]}
act = rx[(rx.first_day <= rx.day_0) & (rx.last_day >= rx.day_0 - 180)]
for k, names in DR.items(): B["on_" + k] = np.where(B.gp == 1, B.eid.isin(set(act[act.name.isin(names)].eid)).astype(float), np.nan)
B["n_drugs"] = np.where(B.gp == 1, B.eid.map(act.groupby("eid").ingredient_id.nunique()).fillna(0), np.nan)
st = rx[rx.name.isin(DR["statin"]) & (rx.first_day <= rx.day_0)].groupby("eid").agg(f=("first_day", "min"), d=("day_0", "first")); B["statin_years"] = np.where(B.on_statin == 1, B.eid.map((st.d - st.f) / 365.25), np.nan)
print("drug history done", flush=True)
# ---- (3) lab trajectories after baseline (GP labs), 6-year window
labs = pd.read_parquet(E + "ukb_fields/gp_labs_clean.parquet").merge(B[["eid", "day_0", "age", "male"]], on="eid"); labs["yr"] = (labs.day - labs.day_0) / 365.25
def slope(fam, conv=None, lo=0, hi=6, minn=3):
    L = labs[(labs.family == fam) & (labs.yr >= lo) & (labs.yr <= hi)].copy()
    if conv: L["value"] = conv(L)
    L = L.dropna(subset=["value"]); g = L.groupby("eid"); n = g.value.size(); L["x"] = L.yr - g.yr.transform("mean"); L["y"] = L.value - g.value.transform("mean")
    s = (L.x * L.y).groupby(L.eid).sum() / (L.x ** 2).groupby(L.eid).sum(); span_ = g.yr.max() - g.yr.min(); ok = (n >= minn) & (span_ >= 2); return s[ok], n
def egfr_conv(L):
    scr = L.value / 88.4; fem = L.male == 0; k = np.where(fem, 0.7, 0.9); al = np.where(fem, -0.241, -0.302); a = L.age + L.yr
    return 142 * np.minimum(scr / k, 1) ** al * np.maximum(scr / k, 1) ** (-1.200) * 0.9938 ** a * np.where(fem, 1.012, 1.0)
def hba_conv(L): return np.where(L.value < 20, (L.value - 2.15) * 10.929, L.value)
s, n = slope("hba1c", hba_conv); B["hba1c_slope"] = B.eid.map(s); B["n_hba1c"] = B.eid.map(n).fillna(0)
s, n = slope("creatinine", egfr_conv); B["egfr_slope"] = B.eid.map(s)
w = labs[labs.family == "weight"]; w0 = w[(w.yr >= -1) & (w.yr <= 1)].groupby("eid").value.mean(); w5 = w[(w.yr >= 4) & (w.yr <= 6)].groupby("eid").value.mean(); B["wt_change"] = B.eid.map(100 * (w5 - w0) / w0)
for k in ("mace", "hf", "death"):   # outcomes from a 6-year landmark, for trajectory questions
    t = B["T_" + k].values; e = B["E_" + k].values; ok = np.isfinite(t) & (t > 6); B["L6_T_" + k] = np.where(ok, t - 6, np.nan); B["L6_E_" + k] = np.where(ok, e, 0)
print("trajectories done", flush=True)
# ---- (4) genotypes
G = pd.read_parquet(D + "geno_targets.parquet"); G.columns = ["eid"] + ["g_" + c for c in G.columns[1:]]; B = B.merge(G, on="eid", how="left")
B.to_parquet(D + "rweq_base.parquet", index=False); os.chmod(D + "rweq_base.parquet", 0o600); print("base", B.shape, "gp", int(B.gp.sum()), "genotyped", int(B[G.columns[1]].notna().sum()))
R = pd.read_parquet(D + "rweq_rx.parquet"); R = R[[c for c in R.columns if not c.startswith(("c_", "on_", "g_")) and c not in ("n_comorb", "n_drugs", "gp", "statin_years")]]
add = [c for c in B.columns if c.startswith(("c_", "g_", "on_")) or c in ("n_comorb", "n_drugs")]; R = R.merge(B[["eid"] + add], on="eid", how="left")
R.to_parquet(D + "rweq_rx.parquet", index=False); os.chmod(D + "rweq_rx.parquet", 0o600); print("rx", R.shape)
