#!/usr/bin/env python3
"""Receipt of one evaluated run (audit 2026-12-12, T6): binds graded/out/<name>.json and graded/out_val/<name>.json to the weights, data and code that made them.
g40_eval.py / g41_derived_val.py stop when an output of the same name exists, without checking what produced it; a receipt makes a stale file detectable.
Usage: python g35_receipt.py --name NAME --merged DIR --adapter DIR  ->  graded/receipts/<name>.json (refuses to overwrite)"""
import json, os, sys, hashlib, argparse, datetime
H = os.path.dirname(os.path.abspath(__file__)) + "/"
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--merged", required=True); ap.add_argument("--adapter", required=True); a = ap.parse_args()
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
run = json.load(open(os.path.dirname(a.adapter.rstrip("/")) + "/run_config.json")); mf = json.load(open(a.merged.rstrip("/") + "/merge_manifest.json"))
assert mf["adapter_sha256"] == run["sft_adapter_sha256"], "the run's start model and the merged model disagree"
for d in ("out", "out_val"):
    o = json.load(open(H + f"{d}/{a.name}.json")); assert os.path.getmtime(H + f"{d}/{a.name}.json") > os.path.getmtime(a.adapter + "/adapter_model.safetensors"), "evaluation file is older than the adapter"
os.makedirs(H + "receipts", exist_ok=True)
r = dict(name=a.name, adapter=os.path.realpath(a.adapter), adapter_sha256=sha(a.adapter + "/adapter_model.safetensors"), merged=mf["merged_realpath"], start_adapter_sha256=mf["adapter_sha256"], data=run["data"], data_sha256=run["data_sha256"],
         out_sha256={d: sha(H + f"{d}/{a.name}.json") for d in ("out", "out_val")}, eval_scripts={f: sha(H + f) for f in ("g40_eval.py", "g41_derived_val.py", "gcommon.py")}, written_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
with open(H + f"receipts/{a.name}.json", "x") as f: json.dump(r, f, indent=1)
print("receipt", a.name)
