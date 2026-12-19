#!/usr/bin/env python3
"""Replication-verified discovery — executor runs only (no judge, no prior): python dv_run.py <split> <reps> <name>=<harness.json> -> out/test/<split>/rows_<name>.json (the file dv_test.py then reuses)."""
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import dv_env as E
SPLIT, REPS = sys.argv[1], int(sys.argv[2]); W = int(os.environ.get("DV_WORKERS", 8)); D = E.OUT + f"test/{SPLIT}/"; os.makedirs(D, exist_ok=True); os.chmod(E.OUT + "test", 0o700); os.chmod(D, 0o700)
for name, path in [a.split("=", 1) for a in sys.argv[3:]]:
    f = D + f"rows_{name}.json"
    if os.path.exists(f): print("exists", f); continue
    rows = E.run(json.load(open(path)), E.PIDS[SPLIT], "q27", REPS, W, label=name); E.save(rows, f); print("saved", f, len(rows), flush=True)
