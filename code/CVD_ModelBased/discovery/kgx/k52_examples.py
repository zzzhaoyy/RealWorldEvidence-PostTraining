#!/usr/bin/env python3
"""KG bridge — concrete examples for the disease-course result, listed for the WHOLE class (nothing is hand-picked). CPU only; needs the position-free answers of k42_order.py.
The class: questions "after which of two diseases is the rate ratio of a later diagnosis further from 1", both diseases never seen in training, truth = a real difference in the held-out regions.
REVERSAL PAIRS: the same two diseases asked about two different later diagnoses where the stronger disease swaps. A model that always names the same disease can never get both right, so "both right" measures
knowledge that is specific to the (disease, later diagnosis) pair. The outcome 'heart_failure' is left out (it is the seen outcome 'hf' under another name), and substance/tobacco use disorder are not paired with each other.
Usage: python kgx/k52_examples.py  ->  screen summary + out/kgx/examples_disease_course.md (every disease pair, every question, untrained and trained answer)"""
import sys, os, json, collections, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import kgenv as K
T2 = K.T2; nm = lambda pid: T2[pid]["entity"]; SAME = {"substance_use_disorder", "tobacco_use_disorder"}
qs = K.questions("cross", "test"); g = np.array([q["gold"] for q in qs]); u = np.array(json.load(open(K.OUT + "order_base__cross__test.json"))["pred_free"]); t = np.array(json.load(open(K.OUT + "order_sft_none__cross__test.json"))["pred_free"])
seen = {(q["fam"], x) for q in K.train_set() for x in ((q["a"], q["b"]) if q["form"] == "within" else (q["target"],))}; grp = collections.defaultdict(list)
for i, q in enumerate(qs):
    if q["fam"] == "C2D" and g[i] != 2 and q["target"] != "heart_failure": grp[frozenset((q["pid"], q["pid_b"]))].append(i)
win = lambda i, p: (qs[i]["pid"], qs[i]["pid_b"], None)[p[i]]; ok = lambda i, p: win(i, p) == win(i, g)
def rev(k): return [(i, j) for i, j in itertools.combinations(grp[k], 2) if win(i, g) != win(j, g) and not {qs[i]["target"], qs[j]["target"]} <= SAME]
rows = []
for k in grp:
    r = rev(k); ix = grp[k]; rows.append(dict(key=k, names=sorted(nm(p) for p in k), n=len(ix), u=sum(ok(i, u) for i in ix), t=sum(ok(i, t) for i in ix), nrev=len(r), ru=sum(ok(i, u) and ok(j, u) for i, j in r), rt=sum(ok(i, t) and ok(j, t) for i, j in r)))
R = [r for r in rows if r["nrev"]]; P = sum(r["nrev"] for r in R)
print(f"disease-course questions with a real difference, two unseen diseases: {sum(r['n'] for r in rows)} questions, {len(rows)} disease pairs | right: untrained {100 * sum(r['u'] for r in rows) / sum(r['n'] for r in rows):.1f}% -> trained {100 * sum(r['t'] for r in rows) / sum(r['n'] for r in rows):.1f}%")
print(f"reversal pairs: {P} from {len(R)} disease pairs | both right: untrained {100 * sum(r['ru'] for r in R) / P:.1f}% -> trained {100 * sum(r['rt'] for r in R) / P:.1f}% | averaged over disease pairs {100 * np.mean([r['ru'] / r['nrev'] for r in R]):.1f}% -> {100 * np.mean([r['rt'] / r['nrev'] for r in R]):.1f}%")
print(f"disease pairs where training helps / hurts / no change (reversal pairs): {sum(r['rt'] > r['ru'] for r in R)} / {sum(r['rt'] < r['ru'] for r in R)} / {sum(r['rt'] == r['ru'] for r in R)}")
L = ["# 病程题的具体例子（整类全部列出，没有挑选）", "", "题目：两个训练里没出现过的疾病，问某个后续诊断在哪个病之后率比更高。真相来自留出地区；率比是可查地区的估计值。答案是按两种选项顺序打分后与位置无关的答案。",
     "", f"- 有真实差别的题 {sum(r['n'] for r in rows)} 道，{len(rows)} 对疾病：未训练答对 {100 * sum(r['u'] for r in rows) / sum(r['n'] for r in rows):.1f}%，训练后 {100 * sum(r['t'] for r in rows) / sum(r['n'] for r in rows):.1f}%。",
     f"- 反转对（同样两个病，换一个后续诊断，更强的病反过来）{P} 对，来自 {len(R)} 对疾病：两道都答对，未训练 {100 * sum(r['ru'] for r in R) / P:.1f}%，训练后 {100 * sum(r['rt'] for r in R) / P:.1f}%。",
     f"- 按疾病对看：训练后更好 {sum(r['rt'] > r['ru'] for r in R)} 对，更差 {sum(r['rt'] < r['ru'] for r in R)} 对，不变 {sum(r['rt'] == r['ru'] for r in R)} 对。", "", "## 每对疾病一行", "", "| 疾病对 | 题数 | 未训练答对 | 训练后答对 | 反转对 | 两道都对：未训练 | 两道都对：训练后 |", "|---|---|---|---|---|---|---|"]
for r in sorted(rows, key=lambda r: (-(r["rt"] - r["ru"]), -r["nrev"], r["names"])): L.append(f"| {r['names'][0]} / {r['names'][1]} | {r['n']} | {r['u']} | {r['t']} | {r['nrev']} | {r['ru']} | {r['rt']} |")
L += ["", "## 每对疾病的全部题目", ""]
for r in sorted(rows, key=lambda r: (-(r["rt"] - r["ru"]), -r["nrev"], r["names"])):
    a, c = sorted(r["key"], key=nm); L += [f"### {nm(a)} 对 {nm(c)}", "", f"| 后续诊断 | {nm(a)} 之后的率比 | {nm(c)} 之后的率比 | 真相 | 未训练 | 训练后 | 这个后续诊断在训练里出现过 |", "|---|---|---|---|---|---|---|"]
    for i in sorted(grp[r["key"]], key=lambda i: (win(i, g) != a, -abs(qs[i]["eff"][0] - qs[i]["eff"][1]))):
        q = qs[i]; e = dict(zip((q["pid"], q["pid_b"]), q["eff"])); f = lambda p: nm(win(i, p)) if win(i, p) else "没有明显差别"
        L.append(f"| {q['target']} | {np.exp(e[a]):.2f} | {np.exp(e[c]):.2f} | {f(g)} | {f(u)}{'' if ok(i, u) else ' ✗'} | {f(t)}{'' if ok(i, t) else ' ✗'} | {'是' if (q['fam'], q['target']) in seen else '否'} |")
    L.append("")
open(K.OUT + "examples_disease_course.md", "w").write("\n".join(L)); print("written", K.OUT + "examples_disease_course.md")
