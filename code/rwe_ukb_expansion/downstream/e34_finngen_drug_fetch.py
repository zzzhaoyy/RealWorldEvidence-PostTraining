#!/usr/bin/env python3
"""External cohort, drug endpoints, step 1 (2026-12-17): FinnGen R10 endpoints that are defined by a medication register instead of a diagnosis.
e30_finngen_fetch.py excluded them by rule (RX_, KELA). Here they become the exposures of a public drug test (e35_finngen_drug_bank.py).
Which endpoints (rule, no hand-picking): every endpoint that occurs in the association files already fetched (ext/finngen_r10/*.csv, lag 0) whose code starts
with RX_ or whose long name contains 'medication' or 'insulin treatment'. Each endpoint's own association file is fetched once from the public Risteys R10 API
(aggregate hazard ratios), 1.5 s apart, generic user agent, nothing sent but the endpoint code. Files go to ext/finngen_r10_drug/ (data only, never run).
Usage: python e34_finngen_drug_fetch.py"""
import csv, glob, os, subprocess, time
H = os.path.dirname(os.path.abspath(__file__)) + "/"; E = H + "ext/finngen_r10/"; OUT = H + "ext/finngen_r10_drug/"; os.makedirs(OUT, exist_ok=True)
cand = {}
for f in sorted(glob.glob(E + "*.csv")):
    for x in csv.DictReader(open(f)):
        if x["hr_lag"] != "0": continue
        for k in ("prior", "outcome"):
            c, n = x[k + "_name"], x[k + "_longname"]
            if c.startswith("RX_") or "medication" in n.lower() or "insulin treatment" in n.lower(): cand[c] = n
print(len(cand), "drug-defined endpoints:", flush=True)
for c in sorted(cand): print("  ", c, "|", cand[c])
open(OUT + "drug_endpoints.tsv", "w").write("".join(f"{k}\t{v}\n" for k, v in sorted(cand.items())))
if os.environ.get("DRY"): raise SystemExit
for i, e in enumerate(sorted(cand)):
    f = OUT + f"{e}.csv"
    if os.path.exists(f) and os.path.getsize(f) > 100: continue
    r = subprocess.run(["curl", "-sS", "-f", "-A", "Mozilla/5.0 (research script)", "--max-time", "60", "-o", f, f"https://r10.risteys.finngen.fi/api/endpoints/{e}/assocs.csv"])
    print(i, e, "ok" if r.returncode == 0 else f"FAILED {r.returncode}", os.path.getsize(f) if os.path.exists(f) else 0, flush=True); time.sleep(1.5)
