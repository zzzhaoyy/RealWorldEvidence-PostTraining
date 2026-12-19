#!/usr/bin/env python3
"""Discovery experiment, step 0 — which entities can carry a problem. Counts come from the gated toolbox on the queryable region D (rounded counts only).
Usage: TB_FOLD=D python dv_entities.py  ->  out/entities_D.json"""
import os, sys, json, time
os.environ.setdefault("TB_FOLD", "D")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.normpath(HERE + "/../toolbox"))
import toolbox2 as tb, toolbox as _t
assert _t.FOLD == "D"
t0 = time.time(); out = dict(conditions={}, drugs={}, columns=sorted(c for c in tb.person().columns if not tb.DG.DENY.match(c)))
for c in tb.diseases():
    r = tb.call("cohort", dict(where=f"h_{c}==1")); out["conditions"][c] = r.get("n") if isinstance(r, dict) else None
print("conditions", len(out["conditions"]), round(time.time() - t0), "s", flush=True)
rx = tb.rxidx(); classes = sorted(rx.cls.unique())          # class names are a menu, not data about people
for c in classes:
    r = tb.call("biomarker_scan", dict(drug_class=c, families=["sbp", "weight"])); ns = [b.get("n") or 0 for b in (r.get("biomarkers") or [])] if isinstance(r, dict) else []
    out["drugs"][c] = max(ns) if ns else 0
print("drugs", len(out["drugs"]), round(time.time() - t0), "s", flush=True)
json.dump(out, open(HERE + "/out/entities_D.json", "w"), indent=0)
