#!/usr/bin/env python3
"""MIMIC-IV, step 5 — the evidence corpus for continued pre-training: every effect of the grid written as a plain declarative sentence with its number, from fold D only (the answers of the questions come from H1 and H2).
Three wordings per effect. No comparison between two effects is ever written: a comparison question can only be answered from the corpus by recalling two numbers and comparing them.
  corpus_train.json   effects whose conditions are all training conditions
  corpus_inj.json     the same plus the effects whose conditions are all TEST conditions (the facts behind the test questions are in the corpus; validation conditions stay out as a control)
No patient data (reads grid.json, split.json). Usage: python mimic/m21_corpus.py"""
import os, json, math, random, collections
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.dirname(HERE), "out", "mimic") + "/"; G = json.load(open(OUT + "grid.json")); SP = json.load(open(OUT + "split.json")); nm = lambda n: SP[n]["name"]
def num(c): l, s = c["D"]; return f"{math.exp(l):.2f}", f"{math.exp(l - 1.96 * s):.2f}", f"{math.exp(l + 1.96 * s):.2f}", l > 0
T = {"COM": [lambda e, t, r, lo, hi, up: f"MIMIC-IV, first hospital encounter. {e} and {t} are recorded together {'more' if up else 'less'} often than expected: age- and sex-standardised odds ratio {r} (95% CI {lo} to {hi}).",
             lambda e, t, r, lo, hi, up: f"In MIMIC-IV adults at their first hospital encounter, patients with {t} have {r} times the odds of also having {e} recorded (95% CI {lo} to {hi}; standardised for age and sex).",
             lambda e, t, r, lo, hi, up: f"Comorbidity at the first hospital encounter (MIMIC-IV): {e} versus no {e}, odds ratio for {t} = {r} [{lo}, {hi}], age- and sex-standardised."],
     "CRS": [lambda e, t, r, lo, hi, up: f"MIMIC-IV, disease course. Among adults with at least two hospital encounters, those with {e} recorded at the first encounter get a new diagnosis of {t} at later encounters at {r} times the rate of those without (95% CI {lo} to {hi}; age- and sex-standardised).",
             lambda e, t, r, lo, hi, up: f"In MIMIC-IV, a first-encounter record of {e} is followed by {'more' if up else 'fewer'} new diagnoses of {t} at later encounters: age- and sex-standardised rate ratio {r} (95% CI {lo} to {hi}).",
             lambda e, t, r, lo, hi, up: f"Disease course (MIMIC-IV): {e} at the first encounter versus no {e}, rate ratio for a new diagnosis of {t} at later encounters = {r} [{lo}, {hi}], age- and sex-standardised."],
     "MRT": [lambda e, t, r, lo, hi, up: f"MIMIC-IV, one-year mortality. Adults with {e} recorded at their first hospital encounter die within one year at {r} times the risk of those without (95% CI {lo} to {hi}; age- and sex-standardised).",
             lambda e, t, r, lo, hi, up: f"In MIMIC-IV, {e} at the first hospital encounter goes with a {'higher' if up else 'lower'} risk of death within one year: age- and sex-standardised risk ratio {r} (95% CI {lo} to {hi}).",
             lambda e, t, r, lo, hi, up: f"One-year mortality after the first hospital encounter (MIMIC-IV): {e} versus no {e}, risk ratio = {r} [{lo}, {hi}], age- and sex-standardised."]}
rows = {"train": [], "inj": []}; n = collections.Counter()
for kind in ("COM", "CRS", "MRT"):
    for e in sorted(G[kind], key=float):
        for t, c in G[kind][e].items():
            if len(c) != 3 or (kind == "COM" and float(e) > float(t)): continue      # the odds ratio is symmetric: one unordered pair once
            r, lo, hi, up = num(c); names = [e] + ([t] if t in SP else []); tr = all(SP[x]["split"] == "train" for x in names); te = all(SP[x]["split"] == "test" for x in names); n[kind, "train"] += tr; n[kind, "test"] += te
            if not (tr or te): continue
            for k, f in enumerate(T[kind]):
                s = f(nm(e), nm(t) if t in SP else "", r, lo, hi, up); rows["inj"].append(s)
                if tr: rows["train"].append(s)
for k, v in rows.items(): random.Random(0).shuffle(v); json.dump(v, open(OUT + f"corpus_{k}.json", "w"))
print("effects written:", dict(n)); print("sentences:", {k: len(v) for k, v in rows.items()}); print("examples:"); [print("  ", s) for s in rows["train"][:4]]
