#!/usr/bin/env python3
"""Effect-modification examples for a candidate motivation figure (2026-12-04, request: "APOE -> dementia, stronger in smokers or non-smokers - this kind of
question is good, why not use it").
Pool (rule-defined): directional effect-modification questions whose answer is the HIGHER-risk group (against the rule 'the lower-risk group shows the stronger
effect') and that claude-opus-5-5 and claude-sonnet-5-5 both answer wrongly in both orders of A/B (d41_frontier_examples.py, clean closed-book calls): 46 of 110.
Chosen from that pool, with the reason:
  apoe_age  G_rs429358|G2D|dementia|age   APOE e4 -> dementia, the example given for this figure; training-split entity (fine for frontier models, NOT a test question
                                          for our trained model); same direction in H1, H2 and the discovery region D
  lpa_sex   G_rs3798220|G2B|lpa|sex       LPA variant -> Lp(a); test split; same direction in H1, H2 and D. Caveat: UK Biobank Lp(a) has an assay range,
                                          and women have higher Lp(a), so part of the sex difference may come from measurement range (not checked)
  Not chosen: VTE -> death by smoking (test, all three frontier wrong) because region D points the other way.
Writes the per-group held-out estimates (H1, H2, inverse-variance pooled; aggregates of the gated effect table), each frontier model's option in the asked
and the swapped order (mapped back), untrained Qwen2.5-7B, and the summary rates of d41 (exceptions vs questions that follow the rule).
Usage: python d42_em_examples.py  ->  out/em_examples.json (mode 600)"""
import json, os, sys, hashlib
H = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"
sys.path.insert(0, D); import dv_spec as S
G = json.load(open(D + "out/subgroup/grid.json")); Q = {q["qid"]: q for q in json.load(open(D + "out/subgroup/questions.json"))}
FJ = json.load(open(H + "out/frontier_examples.json"))
def held(fold, e):
    f = D + "out/judge/" + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
    x = json.load(open(f))["x"]; return tuple(x)
HIGH = {"men", "people aged 60 or older at baseline", "current smokers", "people with obesity (BMI of 30 or more)", "people with diabetes at baseline"}
FR = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5")
pool = [i for i in FJ["sets"]["rate_sub_against"] if all(FJ["per"][f"{m}|{i}"]["asked"] != Q[i[4:]]["gold"] and FJ["per"][f"{m}|{i}"]["swapped"] != Q[i[4:]]["gold"] for m in FR[:2])]
CHOSEN = {"apoe_age": "G_rs429358|G2D|dementia|age", "lpa_sex": "G_rs3798220|G2B|lpa|sex"}
out = dict(pool=dict(n=len(pool), of=len(FJ["sets"]["rate_sub_against"]), ids=pool), examples={}, rates={})
for k, qid in CHOSEN.items():
    assert "sub|" + qid in pool, qid
    q = Q[qid]; pid, fam, t, mod = qid.split("|"); c = next(c for c in G[pid] if c["fam"] == fam and c["target"] == t and c["mod"] == mod)
    hi = next(o for o in q["options"][:2] if o in HIGH); lo = next(o for o in q["options"][:2] if o not in HIGH)
    reg = {}
    for o, e in ((hi, c["claim"]["A"]), (lo, c["claim"]["B"])):
        h = {f: held(f, e) for f in ("H1", "H2")}; reg[o] = dict(H1=list(h["H1"]), H2=list(h["H2"]), pooled=list(S.ivw([h["H1"], h["H2"]])))
    g = q["options"][q["gold"]]; o2 = lo if g == hi else hi
    assert all(reg[g][f][0] > reg[o2][f][0] for f in ("H1", "H2")), qid   # positive effects here; the answer holds in both held-out regions
    dD = dict(zip((hi, lo), (e[0] for e in c["est"]))); assert dD[g] > dD[o2], qid   # and in the discovery region (canonical order: higher-risk group first)
    ans = {m: [q["options"][FJ["per"][f"{m}|sub|{qid}"][x]] if FJ["per"][f"{m}|sub|{qid}"][x] is not None else None for x in ("asked", "swapped")] for m in FR}
    ans["Qwen2.5-7B"] = [q["options"][x] for x in FJ["qwen"][f"Qwen2.5-7B|sub|{qid}"]]
    out["examples"][k] = dict(id=qid, split=q["split"], question=q["question"], options=q["options"], gold=g, regions=reg, regionD=dD, answers=ans)
for s in ("rate_sub_against", "rate_sub_with"):
    out["rates"][s] = {m: FJ["summary"][f"{m}|{s}"] for m in FR + ("Qwen2.5-7B",)}
p = H + "out/em_examples.json"; json.dump(out, open(p, "w"), indent=1); os.chmod(p, 0o600)
print("pool", out["pool"]["n"], "of", out["pool"]["of"])
for k, e in out["examples"].items():
    print(k, e["split"], "gold:", e["gold"]); [print("   ", o, {f: round(v[0], 3) for f, v in r.items()}) for o, r in e["regions"].items()]; [print("   ", m, a) for m, a in e["answers"].items()]
for s, r in out["rates"].items(): print(s, {m: (v["n"], v["acc_asked"], v["acc_both_orders"]) for m, v in r.items()})
