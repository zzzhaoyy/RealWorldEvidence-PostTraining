#!/usr/bin/env python3
"""Check that a merged model directory really is base + the stated LoRA adapter, and write a manifest that later runs must match (audit 2026-12-12, T6).
g30_rl.py used to reuse <tag>/merged whenever its config.json existed, without checking which adapter had been merged into it.
For a sample of LoRA target matrices (first, middle and last layer; all seven module kinds) the difference merged - base is compared with alpha / r * B A of the adapter.
The stated adapter must explain the difference (mean cosine > 0.9; bfloat16 storage keeps it below 1) and must fit better than every other adapter given, on every matrix.
Usage: python g24_verify_merged.py --merged DIR --sft ADAPTER_DIR [--others ADAPTER_DIR ...]  ->  DIR/merge_manifest.json (only when the check passes). CPU only."""
import json, os, sys, glob, hashlib, argparse, datetime
import torch
from safetensors import safe_open
ap = argparse.ArgumentParser(); ap.add_argument("--merged", required=True); ap.add_argument("--sft", required=True); ap.add_argument("--others", nargs="*", default=[]); ap.add_argument("--base", default="/path/to/scratch/models/Qwen2.5-7B-Instruct"); a = ap.parse_args()
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def index(d):
    out = {}
    for f in sorted(glob.glob(d + "/*.safetensors")):
        with safe_open(f, "pt") as s:
            for k in s.keys(): out[k] = f
    return out
def get(ix, k):
    with safe_open(ix[k], "pt") as s: return s.get_tensor(k).float()
real = os.path.realpath(a.merged); B, M = index(a.base), index(real)
cfg = json.load(open(a.sft + "/adapter_config.json")); scale = cfg["lora_alpha"] / cfg["r"]
def lora(d):
    f = d + "/adapter_model.safetensors"; s = safe_open(f, "pt"); return s, set(s.keys())
mods = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]; layers = [0, 13, 27]
def stats_for(d):
    """per checked matrix: cosine between (merged - base) and the adapter's update, and the squared norm of what the adapter leaves unexplained"""
    s, keys = lora(d); cs = []; rs = []
    for L in layers:
        for m in mods:
            w = f"model.layers.{L}.{m}.weight"; ka = f"base_model.model.model.layers.{L}.{m}.lora_A.weight"; kb = ka.replace("lora_A", "lora_B")
            if ka not in keys: continue
            dm = get(M, w) - get(B, w); dw = scale * (s.get_tensor(kb).float() @ s.get_tensor(ka).float())
            cs.append(float(torch.nn.functional.cosine_similarity(dm.flatten(), dw.flatten(), dim=0))); rs.append(float(((dm - dw) ** 2).sum() / (dm ** 2).sum()))
    return cs, rs
own_c, own_r = stats_for(a.sft); oth = {d: stats_for(d) for d in a.others}
res = dict(merged=a.merged, merged_realpath=real, base=a.base, sft_adapter=os.path.realpath(a.sft), adapter_sha256=sha(a.sft + "/adapter_model.safetensors"), matrices_checked=len(own_c), cosine_min=round(min(own_c), 4), cosine_mean=round(sum(own_c) / len(own_c), 4),
           unexplained_share_mean=round(sum(own_r) / len(own_r), 4), unexplained_share_max=round(max(own_r), 4),
           other_adapters={os.path.realpath(d): dict(cosine_mean=round(sum(c) / len(c), 4), unexplained_share_mean=round(sum(r) / len(r), 4), matrices_where_it_fits_better=int(sum(ro <= rw for ro, rw in zip(r, own_r)))) for d, (c, r) in oth.items()},
           rule="pass = all 21 matrices present, mean cosine with the stated adapter > 0.9, and the stated adapter leaves less unexplained than every other adapter on every matrix (adapters trained on overlapping questions from the same seed are correlated, so other adapters do not score 0)",
           verified_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
print(json.dumps(res, indent=1))
ok = len(own_c) == len(layers) * len(mods) and res["cosine_mean"] > 0.9 and all(v["matrices_where_it_fits_better"] == 0 and v["unexplained_share_mean"] > 2 * res["unexplained_share_mean"] for v in res["other_adapters"].values())
if not ok: print("CHECK FAILED: no manifest written"); sys.exit(1)
json.dump(res, open(real + "/merge_manifest.json", "w"), indent=1); print("manifest ->", real + "/merge_manifest.json")
