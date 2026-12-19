#!/usr/bin/env python3
"""RL trial v2 — the offline environment of the rebuilt task (reads out/rl/table2.json only; no data access).

One episode: one entity, one FAMILY of hypotheses (the same kind of effect of that entity on each of a list of targets), a numbered list of targets, a budget of k.
All candidates of an episode have the same form, so the form carries no information; the reward is relative to what is typical for each TARGET across the training entities,
so always choosing targets that pay for everybody earns nothing. What is left to earn is specific to the entity.
The policy names k targets to compute; of those the environment submits the `keep` with the largest region-D score, with plug-in probabilities; reward = sum of their held-out rewards.
Training and validation are scored in held-out region H1, the test in held-out region H2. In validation and test menus every target that is itself a TRAINING entity is removed."""
import os, re, json, random
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.environ.get("RL_OUT") or (os.path.join(os.path.dirname(HERE), "out", "rl") + "/"); OUT = OUT if OUT.endswith("/") else OUT + "/"
TABLE = os.environ.get("RL_TABLE", "table2.json"); GENE = os.environ.get("RL_GENE") or (OUT + "gene.json"); TAG = os.environ.get("RL_TAG", "v2_"); MMAX = 30      # RL_TABLE / RL_TAG: another cohort's table (e.g. table2_aou.json, tag "aou_")
SYSTEM = ("You plan a cohort study of one entity. You get a numbered list of targets. For every target the same kind of effect of the entity would be estimated in about 170,000 adults and then checked in an independent population. "
          "You can afford to compute only a few of them.\n"
          "Pick the targets where the check will reach a clear conclusion that is NOT the usual one for that target. 'Usual' means what is found for most other entities: "
          "an effect that almost every entity shows on a target pays nothing, an effect that is specific to this entity pays, and so does a clear absence of an effect that most entities show. "
          "A clear conclusion needs an effect of at least a factor of 1.2 (or 0.08 SD) that is statistically very clear, or a precise finding of no effect; targets that cannot be decided pay nothing.\n"
          "Reply with ONLY a JSON list of the requested number of different numbers from the list, for example [3,8].")
FAMQ = {"G2B": "Effect to estimate for each target: difference in the baseline biomarker per copy of the variant's counted allele.",
        "G2D": "Effect to estimate for each target: odds ratio of ever having the condition per copy of the variant's counted allele.",
        "C2D": "Effect to estimate for each target: rate of a NEW diagnosis of the target after baseline, in people who already had the entity condition versus people who had not.",
        "C2B": "Effect to estimate for each target: difference in the mean of the measurement between people with a history of the entity condition and people without (suffix _pslope6 = its yearly trend in primary care).",
        "B2C": "Effect to estimate for each target: hazard ratio of developing the entity condition per SD of the baseline biomarker.",
        "G2C": "Effect to estimate for each target: odds ratio of ever having the entity condition per copy of the variant's counted allele.",
        "R2B": "Effect to estimate for each target: change in the primary-care measurement after a first prescription of the drug class, minus the change in matched people who did not start it."}
_T = {}; _G = {}
def table():
    if not _T: _T.update(json.load(open(OUT + TABLE))); _G.update(json.load(open(GENE)) if os.path.exists(GENE) else {})
    return _T
def entity_line(x):
    k, e = x["kind"], x["entity"]
    if k == "gene": return f"genetic variant {e}" + (f" (gene {_G[e]})" if _G.get(e) else "")
    return f"drug class {e} (people who start it for the first time)" if k == "drug" else f"condition {e}"
def tname(fam, t): return f"{t} ({_G[t]})" if fam == "G2C" and _G.get(t) else t
def budget(m): k = int(min(8, max(2, round(m / 4)))); return k, max(1, int(round(0.6 * k)))
def make_tasks(split, n_menus, seed=0, fams=None):
    """tasks of a split. Families with more than MMAX usable targets give n_menus random sub-menus each; smaller families give n_small differently ordered copies (2 for evaluation, n_menus // 4 for training)."""
    T = table(); i = 2 if split == "test" else 1; train = {p for p, x in T.items() if x["split"] == "train"}; tasks = []
    for pid in sorted(T):
        x = T[pid]
        if x["split"] != split: continue
        by = {}
        for c in x["cands"]:
            if split != "train" and (("C_" + c["target"]) in train or ("G_" + c["target"]) in train): continue      # no training entity inside an evaluation hypothesis
            by.setdefault(c["fam"], []).append(c)
        for fam in sorted(by):
            cs = by[fam]
            if len(cs) < 5 or (fams and fam not in fams): continue
            rnd = random.Random(f"{seed}|{split}|{pid}|{fam}"); m = min(MMAX, len(cs)); k, keep = budget(m)
            for j in range(n_menus if len(cs) > MMAX else (max(2, n_menus // 4) if split == "train" else 2)):
                sub = rnd.sample(cs, m)
                user = ("Entity: " + entity_line(x) + "\n" + FAMQ[fam] + "\nTargets:\n" + "\n".join(f"{a + 1}. {tname(fam, c['target'])}" for a, c in enumerate(sub)) + f"\n\nPick {k} numbers:")
                tasks.append(dict(tid=f"{pid}|{fam}#{j}", pid=pid, fam=fam, cluster=x["cluster"], kind=x["kind"], targets=[c["target"] for c in sub], menu=dict(k=k, keep=keep, m=[[c[f"r{i}"], c[f"s{i}"]] for c in sub]),
                                  prompt=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]))
    return tasks
def parse(text, menu):
    g = re.search(r"\[([^\[\]]*)\]", text or "")
    if not g: return None
    out = []
    for t in re.findall(r"-?\d+", g.group(1)):
        i = int(t) - 1
        if 0 <= i < len(menu["m"]) and i not in out: out.append(i)
    return out[:menu["k"]]
def value(picks, menu): return float(sum(menu["m"][i][0] for i in sorted(picks, key=lambda i: -menu["m"][i][1])[:menu["keep"]]))
def reward(text, menu):
    p = parse(text, menu)
    if p is None: return -1.5
    return value(p, menu) - 0.2 * (menu["k"] - len(p))
def complete(text, menu): p = parse(text, menu); return p is not None and len(p) == menu["k"]
def oracle_picks(menu):
    m, k, keep = menu["m"], menu["k"], menu["keep"]; top = [i for i in sorted(range(len(m)), key=lambda i: -m[i][0]) if m[i][0] > 0][:keep]; lo = min([m[i][1] for i in top], default=float("inf"))
    rest = [i for i in range(len(m)) if i not in top]; safe = sorted([i for i in rest if m[i][1] < lo or len(top) < keep], key=lambda i: (-m[i][0], m[i][1])); other = sorted([i for i in rest if i not in safe], key=lambda i: -m[i][0])
    return sorted((top + safe + other)[:k])
def baselines(tasks, seed=0):
    rnd = random.Random(seed); out = {}
    out["random"] = [float(np.mean([value(rnd.sample(range(len(t["menu"]["m"])), t["menu"]["k"]), t["menu"]) for _ in range(200)])) for t in tasks]
    out["no_budget_formula"] = [value(list(range(len(t["menu"]["m"]))), t["menu"]) for t in tasks]
    out["oracle"] = [value(oracle_picks(t["menu"]), t["menu"]) for t in tasks]
    return out
def boot(a, b, clusters, n=4000, seed=7):
    d = np.array(a) - np.array(b); cl = np.array(clusters); keys = list(dict.fromkeys(cl)); ix = {c: np.where(cl == c)[0] for c in keys}; rng = np.random.default_rng(seed); bs = []
    for _ in range(n):
        s = np.concatenate([ix[keys[i]] for i in rng.integers(0, len(keys), len(keys))]); bs.append(d[s].mean())
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
