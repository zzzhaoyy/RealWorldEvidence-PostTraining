#!/usr/bin/env python3
"""Why does CPT help so little? Part 1c, CPU only: how much of each model's test accuracy is answer-share calibration?
For every model, three bias terms (added to the log-scores of A / B / 'no clear difference') are fitted per (cohort, form, family) on the VALIDATION questions
to maximise validation accuracy, then applied unchanged to the test questions. A model whose gain over the untrained model disappears once the untrained
model is calibrated the same way gained calibration, not knowledge. The scores are the position-free sums over the two option orders.
Output: a12_calibration.txt / .json"""
import json, itertools, collections
import numpy as np
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; OUT = B + "cpt_focus_v1/why_cpt/"
Q = {q["id"]: q for q in json.load(open(B + "data/eval_questions.json"))}
RUNS = {"base": [B + "runs/base/eval_base"], "SFT": [B + f"runs/no_cpt_sft_seed{s}/eval_sft" for s in (0, 1)],
        "CPT": [B + f"runs/cpt_small_seed{s}/eval_cpt" for s in (0, 1)] + [B + f"composite_fix_v3/training/runs/cpt_{k}_seed{s}/eval_cpt" for k in ("medium", "full", "broad") for s in (0, 1)],
        "CPT+SFT": [B + f"runs/cpt_small_seed{s}/eval_sft" for s in (0, 1)] + [B + f"composite_fix_v3/training/runs/cpt_{k}_seed{s}/eval_sft" for k in ("medium", "full", "broad") for s in (0, 1)]}
GRID = [np.array([a, b, c]) for a in (0.0,) for b in np.arange(-3, 3.01, 0.5) for c in np.arange(-6, 6.01, 0.5)]
def load(d, cohort, split, form):
    x = json.load(open(f"{d}/{cohort}__{split}__{form}.json")); s = np.array(x["s_orig"]) + np.array(x["s_swap"])[:, [1, 0, 2]]
    return s, np.array(x["gold"]), np.array([Q[i]["family"] for i in x["ids"]])
lines = []; J = {}
def L(s=""): print(s); lines.append(s)
for cohort, form in (("ukb", "within"), ("ukb", "cross"), ("mimic", "within"), ("mimic", "cross")):
    L(f"\n===== {cohort} {form} (test; biases fitted per family on validation)"); J[f"{cohort}_{form}"] = {}
    for m, dirs in RUNS.items():
        raw, cal = [], []
        for d in dirs:
            sv, gv, fv = load(d, cohort, "val", form); st, gt, ft = load(d, cohort, "test", form); pt = st.argmax(1).copy()
            for f in set(ft):
                mv = fv == f
                if mv.sum() < 30: continue
                best = max(GRID, key=lambda b: ((sv[mv] + b).argmax(1) == gv[mv]).mean() + 1e-6 * -np.abs(b).sum()); mt = ft == f; pt[mt] = (st[mt] + best).argmax(1)
            raw.append((st.argmax(1) == gt).mean()); cal.append((pt == gt).mean()); share = (pt == 2).mean()
        J[f"{cohort}_{form}"][m] = dict(raw=100 * float(np.mean(raw)), calibrated=100 * float(np.mean(cal)))
        L(f"  {m:8s} as is {100 * np.mean(raw):5.1f} | calibrated {100 * np.mean(cal):5.1f} | gain from calibration {100 * (np.mean(cal) - np.mean(raw)):+5.1f} | answers 'none' after calibration {100 * share:4.1f}% (truth {100 * (gt == 2).mean():.1f}%)")
    j = J[f"{cohort}_{form}"]
    L(f"  gain over the untrained model after both are calibrated: CPT {j['CPT']['calibrated'] - j['base']['calibrated']:+.1f} | SFT {j['SFT']['calibrated'] - j['base']['calibrated']:+.1f} | CPT+SFT {j['CPT+SFT']['calibrated'] - j['base']['calibrated']:+.1f}")
json.dump(J, open(OUT + "a12_calibration.json", "w"), indent=1); open(OUT + "a12_calibration.txt", "w").write("\n".join(lines))
