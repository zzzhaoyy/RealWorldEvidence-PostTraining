#!/usr/bin/env python3
"""Binds an evaluation output to what it was made with (audit T6, 2026-12-12).
Before, d10_eval.py and g40_eval.py left as soon as a file of the same name existed, so a reused name could silently return the answers of another model, adapter or
question set. Now every new output gets a manifest next to it (<output>.manifest.json): the model directory (path, config hash, size and time of each weight file),
the adapter (hash of its config and weights), the questions (hash of ids, prompts and answers, or of the data files) and the hash of the evaluating script.
An existing output with a manifest is reused only when model, adapter and questions are the same; otherwise the run stops with exit code 1 and asks for a new name.
An existing output WITHOUT a manifest was made before 2026-12-12 and is reused as before, with a printed note (it cannot be checked)."""
import os, json, hashlib
def sha(path, n=16):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()[:n]
def sha_obj(obj, n=16): return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]
def directory(d):
    """identity of a model or adapter directory: small files and adapter weights by content, full model weights by size and modification time."""
    if not d: return None
    d = os.path.realpath(d); out = {"path": d}
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        if not os.path.isfile(p): continue
        if f in ("config.json", "adapter_config.json") or f.startswith("adapter_model"): out[f] = sha(p)
        elif f.endswith((".safetensors", ".bin")): out[f] = [os.path.getsize(p), int(os.path.getmtime(p))]
    return out
def manifest(name, model, adapter, questions, script, **extra):
    return dict(name=name, model=directory(model), adapter=directory(adapter), questions=questions, script=[os.path.basename(script), sha(script)], **extra)
def mfile(outf): return outf[:-5] + ".manifest.json" if outf.endswith(".json") else outf + ".manifest.json"
def reuse(outf, man):
    """True: the output exists and may be reused. False: it does not exist. Stops with exit code 1 when it exists but was made with something else."""
    if not os.path.exists(outf): return False
    if not os.path.exists(mfile(outf)): print("exists (made before 2026-12-12, no manifest to check):", outf); return True
    old = json.load(open(mfile(outf))); diff = [k for k in man if k != "script" and old.get(k) != man[k]]
    if diff: raise SystemExit(f"REFUSED: {outf} exists but was made with a different {', '.join(diff)}. Use a new --name.")
    print("exists, same model, adapter and questions:", outf); return True
def write(outf, obj, man):
    tmp = outf + f".{os.getpid()}.tmp"; json.dump(obj, open(tmp, "w")); os.replace(tmp, outf)
    tmp = mfile(outf) + f".{os.getpid()}.tmp"; json.dump(man, open(tmp, "w"), indent=1); os.replace(tmp, mfile(outf))
