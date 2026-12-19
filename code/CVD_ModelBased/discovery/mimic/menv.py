#!/usr/bin/env python3
"""MIMIC-IV experiment — shared pieces: question sets and the prompt (identical in wording and layout to the UK Biobank closed-book prompt, so that adapters can be moved between the two cohorts). No patient data."""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = ROOT + "/out/mimic/"
SYS = "You are an expert in epidemiology, clinical pharmacology and human genetics. Answer from your own knowledge about what large population cohorts show; no data are available. Reply with ONLY the letter of the option you judge most likely."
_Q = []
def questions(split=None):
    """split: train | seen | val | test (within and cross questions) or rev_val | rev_test (reversal groups); None = everything."""
    if not _Q: _Q.extend(json.load(open(OUT + "questions.json")))
    if split is None: return list(_Q)
    if split.startswith("rev_"): return [q for q in _Q if q["form"] == "rev" and q["split"] == split[4:]]
    return [q for q in _Q if q["form"] != "rev" and q["split"] == split]
def prompt(q): return [{"role": "system", "content": SYS}, {"role": "user", "content": q["question"] + "\n\nOptions:\n" + "\n".join(f"{'ABC'[i]}. {o}" for i, o in enumerate(q["options"])) + "\n\nAnswer (A, B or C):"}]
