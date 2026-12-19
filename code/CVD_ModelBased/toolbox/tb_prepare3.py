#!/usr/bin/env python3
"""Toolbox data layer v3: append psychiatric / neurological / autoimmune conditions to tb/dx.parquet and a few drug classes to tb/rxidx.parquet (needed for knowledge-first multi-hop questions)."""
import pandas as pd, numpy as np, glob, os, pyarrow.parquet as pq
E = "/path/to/cohort_tables/"; D = E + "ukb_cvd/"; T = D + "tb/"
DX = {"mood_disorders": r"^F3[0-9]", "bipolar_disorder": r"^(F30|F31)", "psychotic_disorders": r"^F2[0-9]", "schizophrenia": r"^F20", "substance_use_disorder": r"^F1[1-9]", "tobacco_use_disorder": r"^F17", "stress_related_disorder": r"^F43",
      "eating_disorder": r"^F50", "personality_disorder": r"^F60", "self_harm": r"^(X[67]|X8[0-4]|Z915)", "multiple_sclerosis": r"^G35", "motor_neuron_disease": r"^G122", "lupus": r"^M32", "coeliac_disease": r"^K900", "sarcoidosis": r"^D86",
      "ankylosing_spondylitis": r"^M45", "polymyalgia_giant_cell_arteritis": r"^(M353|M315|M316)", "hyperparathyroidism": r"^E21", "haemochromatosis": r"^E831", "restless_legs_or_other_movement": r"^G25", "bronchiectasis": r"^J47",
      "peripheral_neuropathy_diabetic": r"^(E114|G632|G590)", "obstructive_uropathy": r"^N13", "endometriosis": r"^N80", "thyroid_cancer": r"^C73", "melanoma": r"^C43", "oesophageal_cancer": r"^C15", "stomach_cancer": r"^C16", "ovarian_cancer": r"^C56",
      "heart_block_pacemaker": r"^(I441|I442|Z950)", "infective_endocarditis": r"^I33", "pericarditis": r"^(I30|I31)", "subarachnoid_haemorrhage": r"^I60", "retinal_vascular_occlusion": r"^H34", "tinnitus": r"^H931", "vertigo": r"^(H81|R42)"}
cols = None; parts = []
for p in sorted(glob.glob(D + "part*.parquet")):
    if cols is None: cols = ["eid", "53-0.0"] + [c for c in pq.read_schema(p).names if c.startswith(("41270-", "41280-"))]
    parts.append(pd.read_parquet(p, columns=cols))
df = pd.concat(parts, ignore_index=True).replace("", np.nan); df["eid"] = df.eid.astype(int); t0 = pd.to_datetime(df["53-0.0"], errors="coerce"); out = []
for c in [c for c in df.columns if c.startswith("41270-")]:
    s = df[c]; m = s.notna(); out.append(pd.DataFrame({"eid": df.eid[m].values, "code": s[m].values, "date": pd.to_datetime(df[c.replace("41270", "41280")][m], errors="coerce").values}))
icd = pd.concat(out, ignore_index=True).merge(pd.DataFrame({"eid": df.eid, "b": t0}), on="eid"); icd["yr"] = (icd.date - icd.b).dt.days / 365.25; del df, parts
M = pd.read_parquet(T + "dx.parquet")
for k, pat in DX.items():
    f = icd[icd.code.str.match(pat)].groupby("eid").yr.min(); M["t_" + k] = M.eid.map(f).astype("float32"); print(k, int(M["t_" + k].notna().sum()), int((M["t_" + k] <= 0).sum()), flush=True)
M.to_parquet(T + "dx.parquet", index=False); os.chmod(T + "dx.parquet", 0o600)
rx = pd.read_parquet(E + "rx.parquet").merge(pd.read_parquet(E + "ingredients.parquet")[["ingredient_id", "name"]], on="ingredient_id"); rx["name"] = rx.name.str.lower(); span = pd.read_parquet(E + "rx_span.parquet")
CL = {"lithium": ["lithium", "lithium carbonate", "lithium citrate"], "antidementia": ["donepezil", "memantine", "rivastigmine", "galantamine"], "dopaminergic": ["levodopa", "co-careldopa", "co-beneldopa", "ropinirole", "pramipexole", "rotigotine"],
      "triptan": ["sumatriptan", "rizatriptan", "zolmitriptan", "eletriptan", "naratriptan"], "aminosalicylate": ["mesalazine", "sulfasalazine"], "iron": ["ferrous sulfate", "ferrous fumarate"], "nicotine_replacement": ["nicotine", "varenicline"]}
R = pd.read_parquet(T + "rxidx.parquet"); R = R[~R.cls.isin(CL)]; add = []
for c, names in CL.items():
    g = rx[rx.name.isin(names)].groupby("eid").agg(idx=("first_day", "min"), last=("last_day", "max"), scripts=("n_scripts", "sum")).reset_index().merge(span, on="eid"); g = g[g.idx - g.first_rx_day >= 365]; g["cls"] = c; add.append(g[["eid", "cls", "idx", "last", "scripts", "last_rx_day"]]); print(c, len(g), flush=True)
pd.concat([R] + add).to_parquet(T + "rxidx.parquet", index=False); os.chmod(T + "rxidx.parquet", 0o600)
