#!/usr/bin/env python3
"""Judgement task — was the knowledge already inside the UNTRAINED model?   Linear read-out from frozen activations (no weight of the language model is changed).
For every question the untrained model reads the same prompt as in the closed-book test; the activation of the last token at a few layers is stored. A logistic regression is fitted on the training questions (training entities)
and applied to questions about unseen entities. Layer and regularisation are chosen on the validation entities; the test split is used once. The same read-out is also applied to test questions with the entity's name hidden.
Usage: CUDA_VISIBLE_DEVICES=0 python rl/r58_judge_probe.py   ->  out/rl/judge_probe.json  (activations cached in /path/to/scratch/models/rl_tmp/judge_probe_acts.npz)"""
import sys, os, json, collections
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import judgeenv as J
MODEL = "/path/to/scratch/models/Qwen2.5-7B-Instruct"; LAYERS = (12, 16, 20, 24, 28); cache = "/path/to/scratch/models/rl_tmp/judge_probe_acts.npz"
tr, va, te = J.questions("train"), J.questions("val"), J.questions("test"); teh = [J.masked(q) for q in te]; sets = dict(train=tr, val=va, test=te, test_hidden=teh)
if not os.path.exists(cache):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"; m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0}).eval(); A = {}
    for name, qs in sets.items():
        acc = {L: [] for L in LAYERS}
        for i in range(0, len(qs), 32):
            ps = [tok.apply_chat_template(J.prompt(q), tokenize=False, add_generation_prompt=True) for q in qs[i:i + 32]]; enc = tok(ps, return_tensors="pt", padding=True).to(0)
            with torch.no_grad(): hs = m(**enc, output_hidden_states=True).hidden_states
            for L in LAYERS: acc[L].append(hs[L][:, -1].float().cpu().numpy().astype(np.float16))
        for L in LAYERS: A[f"{name}_L{L}"] = np.concatenate(acc[L])
        print(name, len(qs), "done", flush=True)
    np.savez(cache, **A); del m; torch.cuda.empty_cache()
A = np.load(cache); y = {k: np.array([q["gold"] for q in v]) for k, v in sets.items()}
from sklearn.linear_model import LogisticRegression
def fit(X, Y, wd):
    """multinomial logistic regression with L2 on the CPU (wd is the inverse of sklearn's C per sample)."""
    return LogisticRegression(C=1.0 / (wd * len(Y)), max_iter=400).fit(X, Y)
def apply(clf, X): return clf.predict(X)
best = (-1, None, None)
for L in LAYERS:
    Xtr = A[f"train_L{L}"].astype(np.float32); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Z = lambda k: ((A[f"{k}_L{L}"].astype(np.float32) - mu) / sd)
    for wd in (1e-3, 1e-2, 1e-1, 1.0):
        Wb = fit(Z("train"), y["train"], wd); a_tr = (apply(Wb, Z("train")) == y["train"]).mean(); a_va = (apply(Wb, Z("val")) == y["val"]).mean(); print(f"   layer {L:2d} L2 {wd:g}: training entities {100 * a_tr:.1f}, validation entities {100 * a_va:.1f}", flush=True)
        if a_va > best[0]: best = (a_va, L, wd)
_, L, wd = best; print(f"chosen on validation entities: layer {L}, L2 {wd:g}"); Xtr = A[f"train_L{L}"].astype(np.float32); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Z = lambda k: ((A[f"{k}_L{L}"].astype(np.float32) - mu) / sd); Wb = fit(Z("train"), y["train"], wd)
pv, pt, ph = apply(Wb, Z("val")), apply(Wb, Z("test")), apply(Wb, Z("test_hidden")); typ_v, typ_t = J.typical_baseline()(va), J.typical_baseline()(te)
print(f"\n== val: {len(va)} questions"); print("  " + J.report("entity-blind statistic", va, typ_v)); print("  " + J.report("read-out, untrained model", va, pv, ref=typ_v)); print("  " + J.report("fine-tuned", va, json.load(open(J.OUT + "judge_sft_val.json"))["pred"], ref=pv))
M = json.load(open(J.OUT + "judge_mask_test.json"))
print(f"\n== test: {len(te)} questions, {len({q['pid'] for q in te})} unseen entities"); print("  " + J.report("entity-blind statistic", te, typ_t)); print("  " + J.report("read-out, name shown", te, pt, ref=typ_t)); print("  " + J.report("read-out, name hidden", te, ph, ref=pt))
print("  " + J.report("fine-tuned, name shown", te, M["trained_named"], ref=pt)); print("  " + J.report("fine-tuned, name hidden", te, M["trained_hidden"], ref=ph))
g = y["test"]; w = np.array(typ_t) != g; print(f"  where the entity-blind statistic is wrong (n={w.sum()}): read-out {100 * (pt[w] == g[w]).mean():.1f}, fine-tuned {100 * (np.array(M['trained_named'])[w] == g[w]).mean():.1f}, untrained answers {100 * (np.array(M['base_named'])[w] == g[w]).mean():.1f}")
print(f"  agreement between read-out and fine-tuned answers: {100 * (pt == np.array(M['trained_named'])).mean():.1f}%")
json.dump(dict(layer=L, l2=wd, val=[int(x) for x in pv], test=[int(x) for x in pt], test_hidden=[int(x) for x in ph]), open(J.OUT + "judge_probe.json", "w"))
