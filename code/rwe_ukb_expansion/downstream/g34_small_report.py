#!/usr/bin/env python3
"""Analysis of the small-budget acquisition experiment, exactly as pre-registered in out/g_small_prereg.json (g13_prereg_small.py, 2026-12-12).
It is the analysis code of g32_conf_report.py (frozen by the first pre-registration, not edited) with stated substitutions, each of which must match the stated
number of times: the pre-registration file, the run prefix gs_, the output files, the rounds reported alone (first and last) and the secondary comparisons.
Score of a run: forced choice between the two directions on directional questions, macro over the scored types of the confirmatory test, mean over rounds 1-5
(60, 120, 180, 240 and 300 released answers). Arm = mean over seeds. Intervals and p-values as in g32 (clusters and training seeds resampled in the same draw,
Holm over the primary comparisons). Refuses to print any score until the whole grid exists.   Usage: python g34_small_report.py [--status] -> out/g_small_report.json / .txt"""
import os, sys
H = os.path.dirname(os.path.abspath(__file__)) + "/"; src = open(H + "g32_conf_report.py").read()
K3 = '(("mean", {}), ("r4", dict(rounds=[ROUNDS - 1])), ("three", dict(k=1, M=TA)))'
SUBS = [('"out/g_conf_prereg.json"', '"out/g_small_prereg.json"', 1), ('f"gc_{a}_s{s}_r{r}_test"', 'f"gs_{a}_s{s}_r{r}_test"', 2),
        (K3, '(("mean", {}), ("r4", dict(rounds=[ROUNDS - 1])), ("r1", dict(rounds=[0])), ("three", dict(k=1, M=TA)))', 2),
        ('for c in ("BAL - PROP", "DEF - ONE", "DEFU - DEF"):', 'for c in ("BAL - PROP", "DEFU - DEF", "BALU - BAL"):', 1),
        ('J["secondary"][c + " | round 4"] = comp("r4", *c.split(" - "));', 'J["secondary"][c + " | last round"] = comp("r4", *c.split(" - ")); J["secondary"][c + " | round 1"] = comp("r1", *c.split(" - "));', 1),
        ('"out/g_conf_report.json"', '"out/g_small_report.json"', 1), ('"out/g_conf_report.txt"', '"out/g_small_report.txt"', 1),
        ('L = [f"confirmatory test:', 'L = [f"small-budget experiment, confirmatory test:', 1)]
for old, new, n in SUBS:
    assert src.count(old) == n, (src.count(old), old)
    src = src.replace(old, new)
exec(compile(src, H + "g32_conf_report.py", "exec"), {"__name__": "__main__", "__file__": H + "g32_conf_report.py"})
