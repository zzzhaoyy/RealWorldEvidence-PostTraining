#!/usr/bin/env python3
"""Step 0b — new diagnoses after baseline for every hospital-record condition in region D (gated, rounded counts), used by the rule that defines the EXTENDED test set.
Usage: TB_FOLD=D python dv_entities2.py -> out/entities_D_incident.json"""
import os, sys, json, time
os.environ.setdefault("TB_FOLD", "D")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.normpath(HERE + "/../toolbox"))
import toolbox2 as tb, toolbox as _t
assert _t.FOLD == "D"
out = {}; t0 = time.time()
for c in tb.diseases():
    r = tb.call("incidence_rate", dict(where="all", outcome=c)); out[c] = (r.get("events") if isinstance(r, dict) else None) or next((g.get("events") for g in (r.get("groups") or r.get("rows") or []) if isinstance(g, dict)), None) if isinstance(r, dict) else None
    if len(out) == 1: print(json.dumps(r)[:400])
json.dump(out, open(HERE + "/out/entities_D_incident.json", "w"), indent=0); print(len(out), round(time.time() - t0), "s"); print(sorted(out.items(), key=lambda x: -(x[1] or 0))[:8])
