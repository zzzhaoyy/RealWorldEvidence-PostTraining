#!/usr/bin/env python3
"""Deeper questions — shared pieces: the effect-modification questions and the prompt (same system text and layout as the other question sets). No data access."""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT + "/kgx")
import kgenv as K
OUT = ROOT + ("/out/subgroup_v2/" if os.environ.get("SUB_SET") == "v2" else "/out/subgroup/"); _Q = None   # SUB_SET=v2: the eight further modifiers (2026-12-04)
def questions(split=None):
    global _Q
    if _Q is None: _Q = json.load(open(OUT + "questions.json"))
    return [q for q in _Q if split is None or q["split"] == split]
def prompt(q): return K.prompt(q, "none")
