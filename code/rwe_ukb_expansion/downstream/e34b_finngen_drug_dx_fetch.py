#!/usr/bin/env python3
"""External cohort, drug endpoints, step 1b (2026-12-17): the later diagnoses of the drug test. Risteys reports survival results of a drug endpoint for about 110
outcome endpoints, of which only 37 are among the 185 diagnoses of the disease bank. Rule for the added diagnoses (the naming rule of e30_finngen_fetch.py, no
hand-picking): outcomes (lag 0) of the drug endpoints kept by e35 whose code has a chapter prefix (letters + digits + '_') and none of the administrative or
alternative-definition markers of e30, and that Risteys reports for at least half of the drug endpoints. Their own association files are fetched once (public Risteys R10 API, aggregate hazard ratios, 1.5 s apart, generic user
agent, nothing sent but the endpoint code) so that the NESTED rule of e31 (HR above 20 between two endpoints) can be applied to them. Files go to
ext/finngen_r10_drug/dx/ (data only, never run). Usage: python e34b_finngen_drug_dx_fetch.py"""
import csv, glob, os, re, subprocess, time
H = os.path.dirname(os.path.abspath(__file__)) + "/"; ED = H + "ext/finngen_r10_drug/"; OUT = ED + "dx/"; os.makedirs(OUT, exist_ok=True)
SEL = dict(l.rstrip("\n").split("\t") for l in open(H + "ext/finngen_r10/endpoints_selected.tsv")); ALLD = dict(l.rstrip("\n").split("\t") for l in open(ED + "drug_endpoints.tsv"))
DRUG = {c for c, n in ALLD.items() if c.startswith("RX_") or (("medication" in n.lower() or "insulin treatment" in n.lower()) and " and " not in n and "adverse effect" not in n)}
BAD = ("KELA", "KRA_", "RX_", "FG_", "DEATH", "EXMORE", "EXALLC", "WIDE", "INCLAVO", "ONLYAVO", "AVO", "REIMB", "_AND_", "ALLCAUSE", "_NOS", "OPER", "CARIES", "PULPITIS",
       "_K_", "HARD", "_PRIM", "_SEC", "_STRICT", "MALEGEN", "OTHER", "OTH", "CHAPTER", "_FG", "ICDMAIN", "INTERMED", "_ANY", "_COMB", "_DIAG", "_NONPREG", "INCL", "EXCL")
cand = {}; cnt = {}
for d in sorted(DRUG):
    for x in csv.DictReader(open(ED + d + ".csv")):
        o = x["outcome_name"]
        if x["hr_lag"] == "0" and x["prior_name"] == d and x["hr"] and o not in SEL and o not in ALLD and re.match(r"^[A-Z]+[0-9]+_", o) and not any(b in o for b in BAD):
            cand[o] = x["outcome_longname"]; cnt[o] = cnt.get(o, 0) + 1
cand = {o: n for o, n in cand.items() if cnt[o] >= (len(DRUG) + 1) // 2}      # reported for at least half of the drug endpoints (statins alone have 2,195 outcomes)
print(len(cand), "added diagnoses", flush=True)
open(ED + "dx_added.tsv", "w").write("".join(f"{k}\t{v}\n" for k, v in sorted(cand.items())))
if os.environ.get("DRY"): raise SystemExit
for i, e in enumerate(sorted(cand)):
    f = OUT + f"{e}.csv"
    if os.path.exists(f) and os.path.getsize(f) > 100: continue
    r = subprocess.run(["curl", "-sS", "-f", "-A", "Mozilla/5.0 (research script)", "--max-time", "60", "-o", f, f"https://r10.risteys.finngen.fi/api/endpoints/{e}/assocs.csv"])
    print(i, e, "ok" if r.returncode == 0 else f"FAILED {r.returncode}", flush=True); time.sleep(1.5)
