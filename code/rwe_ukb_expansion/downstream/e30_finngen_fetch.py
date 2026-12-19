#!/usr/bin/env python3
"""External cohort, step 1 (2026-12-03): fetch endpoint-to-endpoint survival results of FinnGen R10 (public Risteys R10 API, aggregate hazard ratios;
about 400,000 Finnish biobank participants linked to national registries; Cox model with the prior endpoint as a time-varying exposure, adjusted for birth
year and sex). Neither UK Biobank nor MIMIC: a third population, a different design and a different coding (FinnGen endpoints).
Which endpoints (rule, no hand-picking): the outcomes of the type 2 diabetes file already fetched (lag 0) whose code has a chapter prefix (letters + digits +
'_', e.g. I9_, J10_, N14_) and none of the administrative / alternative-definition markers below, with at least 1,000 people (N), plus T2D itself.
Each endpoint's file is fetched once, 1.5 s apart, generic user agent, nothing sent but the endpoint code. Files go to ext/finngen_r10/ (data only, never run).
Usage: python e30_finngen_fetch.py <T2D_assocs.csv>"""
import csv, sys, os, re, time, subprocess
H = os.path.dirname(os.path.abspath(__file__)) + "/"; OUT = H + "ext/finngen_r10/"; os.makedirs(OUT, exist_ok=True)
BAD = ("KELA", "KRA_", "RX_", "FG_", "DEATH", "EXMORE", "EXALLC", "WIDE", "INCLAVO", "ONLYAVO", "AVO", "REIMB", "_AND_", "ALLCAUSE", "_NOS", "OPER", "CARIES", "PULPITIS",
       "_K_", "HARD", "_PRIM", "_SEC", "_STRICT", "MALEGEN", "OTHER", "OTH", "CHAPTER", "_FG", "ICDMAIN", "INTERMED", "_ANY", "_COMB", "_DIAG", "_NONPREG", "INCL", "EXCL")
rows = list(csv.DictReader(open(sys.argv[1])))
cand = {}
for x in rows:
    if x["hr_lag"] != "0" or x["prior_name"] != "T2D": continue
    o = x["outcome_name"]
    if not re.match(r"^[A-Z]+[0-9]+_", o) or any(b in o for b in BAD): continue
    if float(x["N"] or 0) >= 1000: cand[o] = x["outcome_longname"]
cand["T2D"] = "Type 2 diabetes, definitions combined"
print(len(cand), "endpoints:", ", ".join(sorted(cand)), flush=True)
open(OUT + "endpoints_selected.tsv", "w").write("".join(f"{k}\t{v}\n" for k, v in sorted(cand.items())))
if os.environ.get("DRY"): sys.exit()
for i, e in enumerate(sorted(cand)):
    f = OUT + f"{e}.csv"
    if os.path.exists(f) and os.path.getsize(f) > 100: continue
    url = f"https://r10.risteys.finngen.fi/api/endpoints/{e}/assocs.csv"
    r = subprocess.run(["curl", "-sS", "-f", "-A", "Mozilla/5.0 (research script)", "--max-time", "60", "-o", f, url])
    print(i, e, "ok" if r.returncode == 0 else f"FAILED {r.returncode}", flush=True); time.sleep(1.5)
