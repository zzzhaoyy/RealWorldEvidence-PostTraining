#!/usr/bin/env python3
"""Evaluation of the graded-reward forms on UNSEEN entities (greedy replies, at most 12 new tokens).
  NUM   score (1 exact -> 0 at the family tolerance), mean absolute error on the gold scale, share of unparsable replies
  LIST  score = summed true effect of the three chosen targets / that of the best three; share of unparsable replies
  DERIVED COMPARISONS  the UK Biobank test comparison questions (one entity, two targets; one target, two entities) of the families C2D / C2B / B2C / R2B whose true answer
        is a direction are answered WITHOUT asking them: the model is asked the number for each of the two cells and the larger absolute value wins (a tie counts one half).
        This puts the number model on the forced-choice scale of the letter models (d23_direction.py).
References computed here: the entity-blind 'typical' value of the target (median over the training entities; family median when the target is new).
Usage: CUDA_VISIBLE_DEVICES=<gpu> python g40_eval.py --name NAME [--model DIR] [--adapter DIR] [--splits test,val]  ->  graded/out/NAME.json"""
import json, os, sys, time, argparse, math
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import gcommon as C
sys.path.insert(0, "/path/to/workspace/CVD_ModelBased/discovery/kgx"); import kgenv as K
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--model", default=C.M7); ap.add_argument("--adapter", default=""); ap.add_argument("--bs", type=int, default=128); ap.add_argument("--splits", default="test,val"); a = ap.parse_args()
os.makedirs(C.HERE + "out", exist_ok=True); OUTF = C.HERE + f"out/{a.name}.json"
sys.path.insert(0, os.path.normpath(C.HERE + "../downstream")); import evalguard as EG      # 2026-12-12 (audit T6): reuse an existing output only when it was made with the same model, adapter and data files
MAN = EG.manifest(a.name, a.model, a.adapter, {f: EG.sha(C.HERE + f) for f in ["typical.json"] + [f"{form}_{sp}.json" for sp in a.splits.split(",") for form in ("num", "list")]}, os.path.abspath(__file__), splits=a.splits)
if EG.reuse(OUTF, MAN): raise SystemExit
SCALE = {"C2D": "ratio", "B2C": "ratio", "C2B": "sd", "R2B": "sd"}; TYP = json.load(open(C.HERE + "typical.json"))
def typical(f, t): return TYP["target"].get(f"{f}|{t}", TYP["family"][f])
items = []                                             # (key, messages)
for sp in a.splits.split(","):
    for form in ("num", "list"):
        for r in json.load(open(C.HERE + f"{form}_{sp}.json")): items.append((r["id"], r["messages"][:2]))
CMP = []                                               # derived comparisons: (qid, form, fam, cell a, cell b, gold, cluster)
need = {}
for form in ("within", "cross"):
    for q in K.questions(form, "test"):
        if q["fam"] not in SCALE or q["gold"] == 2: continue
        ca, cb = ((q["pid"], q["fam"], q["a"]), (q["pid"], q["fam"], q["b"])) if form == "within" else ((q["pid"], q["fam"], q["target"]), (q["pid_b"], q["fam"], q["target"]))
        CMP.append(dict(qid=q["qid"], form=form, fam=q["fam"], a="|".join(ca), b="|".join(cb), gold=q["gold"], cluster=q["cluster"], cluster_b=q.get("cluster_b")))
        for c in (ca, cb): need["|".join(c)] = c
have = {k for k, _ in items}
for k, (pid, fam, t) in need.items():
    if "num|" + k not in have: items.append(("num|" + k, [{"role": "system", "content": C.SYS}, {"role": "user", "content": C.NUMQ[fam](K.T2[pid]["entity"], t)}]))
from transformers import AutoTokenizer, AutoModelForCausalLM
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = "left"; m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map={"": 0})
if a.adapter:
    from peft import PeftModel
    m = PeftModel.from_pretrained(m, a.adapter)
m.eval(); ps = [tok.apply_chat_template(mm, tokenize=False, add_generation_prompt=True, enable_thinking=False) for _, mm in items]; order = sorted(range(len(ps)), key=lambda i: len(ps[i])); rep = [None] * len(ps); t0 = time.time()
for s in range(0, len(order), a.bs):
    ix = order[s:s + a.bs]; enc = tok([ps[i] for i in ix], return_tensors="pt", padding=True).to(0)
    with torch.inference_mode(): out = m.generate(**enc, do_sample=False, max_new_tokens=12, pad_token_id=tok.pad_token_id)
    for i, t in zip(ix, tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)): rep[i] = t.strip()
REP = {k: r for (k, _), r in zip(items, rep)}; res = dict(name=a.name, model=a.model, adapter=a.adapter, replies=REP, summary={})
print(f"{a.name}: {len(items)} prompts in {time.time() - t0:.0f}s")
for sp in a.splits.split(","):
    num = json.load(open(C.HERE + f"num_{sp}.json")); lst = json.load(open(C.HERE + f"list_{sp}.json")); S = {}
    for f in list(SCALE) + ["all"]:
        q = [r for r in num if f == "all" or r["fam"] == f]
        if not q: continue
        sc = [C.score_num(REP[r["id"]], r["gold"], r["fam"], r["scale"]) for r in q]; pr = [C.parse_num(REP[r["id"]], r["scale"]) for r in q]; ty = [max(0.0, 1 - abs(r["typical"] - r["gold"]) / C.TOL[r["fam"]]) for r in q]
        ok = [i for i, p in enumerate(pr) if p is not None]; err = [abs(pr[i] - q[i]["gold"]) for i in ok]; g = np.array([q[i]["gold"] for i in ok]); p = np.array([pr[i] for i in ok])
        S["num_" + f] = dict(n=len(q), score=100 * float(np.mean([0.0 if s is None else s for s in sc])), unparsable=100 * float(np.mean([s is None for s in sc])), mae=float(np.mean(err)) if err else None, corr=float(np.corrcoef(g, p)[0, 1]) if len(ok) > 2 and p.std() > 0 else None,
                             typical_score=100 * float(np.mean(ty)), typical_mae=float(np.mean([abs(r["typical"] - r["gold"]) for r in q])))
    for f in ("C2D", "C2B", "all"):
        q = [r for r in lst if f == "all" or r["fam"] == f]
        if not q: continue
        sc = [C.score_list(REP[r["id"]], r["gains"], r["best"]) for r in q]
        S["list_" + f] = dict(n=len(q), score=100 * float(np.mean([0.0 if s is None else s for s in sc])), unparsable=100 * float(np.mean([s is None for s in sc])), typical_score=100 * float(np.mean([sum(r["gains"][i] for i in r["typical_pick"]) / sum(r["gains"][i] for i in r["best"]) for r in q])))
    res["summary"][sp] = S
    print(f"  [{sp}] NUM score (100 = exact, about 50 = always the family median) / mean abs error / unparsable %, with the entity-blind typical value in brackets")
    for k, v in S.items():
        if k.startswith("num_"): print(f"     {k[4:]:4s} n {v['n']:4d} | score {v['score']:5.1f} [{v['typical_score']:5.1f}] | error {v['mae'] if v['mae'] is None else round(v['mae'], 3)} [{v['typical_mae']:.3f}] | correlation with gold {v['corr'] if v['corr'] is None else round(v['corr'], 2)} | unparsable {v['unparsable']:.1f}")
    for k, v in S.items():
        if k.startswith("list_"): print(f"     LIST {k[5:]:4s} n {v['n']:4d} | score {v['score']:5.1f} [typical pick {v['typical_score']:5.1f}] | unparsable {v['unparsable']:.1f}")
def mag(key, fam):
    p = C.parse_num(REP.get("num|" + key, ""), SCALE[fam]); return None if p is None else abs(p)
D = []
for c in CMP:
    pa, pb = mag(c["a"], c["fam"]), mag(c["b"], c["fam"]); ta, tb = (abs(typical(c["fam"], k.split("|")[2])) for k in (c["a"], c["b"]))
    ok = 0.5 if pa is None or pb is None or pa == pb else float((0 if pa > pb else 1) == c["gold"]); tok_ = 0.5 if ta == tb else float((0 if ta > tb else 1) == c["gold"]); D.append(dict(c, ok=ok, typical_ok=tok_))
res["derived"] = D
for form in ("within", "cross"):
    q = [d for d in D if d["form"] == form]
    print(f"  DERIVED COMPARISONS, {form}: n {len(q)} | forced choice from the two numbers {100 * np.mean([d['ok'] for d in q]):.1f} | from the typical values {100 * np.mean([d['typical_ok'] for d in q]):.1f} | by family " + ", ".join(f"{f} {100 * np.mean([d['ok'] for d in q if d['fam'] == f]):.1f}" for f in SCALE if any(d['fam'] == f for d in q)))
EG.write(OUTF, res, MAN)
