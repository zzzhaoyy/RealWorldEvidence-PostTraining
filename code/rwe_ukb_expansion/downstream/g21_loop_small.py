#!/usr/bin/env python3
"""Small-budget acquisition experiment (request of 2026-12-12: 'run the small-budget experiment with 60 answers per round').
Why: in the development runs every arm closes in on the others once a few hundred answers are released, so a selection rule can matter mostly below 300 answers.
This script runs the loop of g20_loop.py, which is frozen by the pre-registration of the first confirmatory grid and is NOT edited. It reads that file and makes
four stated substitutions (each must match exactly once), then executes it:
  1  prefix gs_ and the confirmatory test set (suite_gconf.json, validation entities) for every run
  2  the diagnosis is updated every 15 released answers (g20: every 30), so a round of 60 has four updates
  3  training steps of a round = number of answers released so far (60, 120, ..., 300; batch 32, about 32 passes per question in every round).
     g20 uses 300 steps whatever the data size, which would be 160 passes over 60 questions. Round 5 here (300 answers, 300 steps) has the recipe of round 1 of g20.
  4  five rounds of 60 answers, fixed here and not selectable on the command line
Everything else (types, pool, arms, floor, shrinkage, decay, seeds of the draws, trainer, evaluation) is the code of g20_loop.py.
Usage: python g21_loop_small.py --arm <PROP|BAL|DEF|BALU|DEFU|HBOS|DEFPERM> --seed S [--dry]
Outputs: train/gs_<arm>_s<seed>_r<r>.json, runs/gs_<arm>_s<seed>_r<r>/, out/gs_<arm>_s<seed>_r<r>_test.json (+ _pool.json), out/gs_<arm>_s<seed>_sel.json"""
import os, sys
H = os.path.dirname(os.path.abspath(__file__)) + "/"; ROUNDS, BATCH = 5, 60
src = open(H + "g20_loop.py").read()
SUBS = [('PRE = "gc" if a.conf else "g"; TEST_SUITE = "suite_gconf.json" if a.conf else "suite_gtest.json"', 'PRE = "gs"; TEST_SUITE = "suite_gconf.json"'),
        ('MINI, FLOOR, KAPPA, DECAY = 30, 0.2, 4.0, 0.25', 'MINI, FLOOR, KAPPA, DECAY = 15, 0.2, 4.0, 0.25'),
        ('"--epochs", "6", "--max-steps", str(a.steps)])', '"--epochs", "6", "--max-steps", str(len(rows))])')]
for old, new in SUBS:
    assert src.count(old) == 1, old
    src = src.replace(old, new)
args = sys.argv[1:]; i = 0; keep = []
while i < len(args):
    if args[i] in ("--arm", "--seed"): keep += args[i:i + 2]; i += 2
    elif args[i] == "--dry": keep.append(args[i]); i += 1
    else: raise SystemExit(f"g21_loop_small.py takes --arm, --seed and --dry only (got {args[i]})")
arm = keep[keep.index("--arm") + 1]; assert arm in ("PROP", "BAL", "DEF", "BALU", "DEFU", "HBOS", "DEFPERM"), arm
sys.argv = [H + "g20_loop.py"] + keep + ["--rounds", str(ROUNDS), "--batch", str(BATCH), "--conf"]
exec(compile(src, H + "g20_loop.py", "exec"), {"__name__": "__main__", "__file__": H + "g20_loop.py"})
