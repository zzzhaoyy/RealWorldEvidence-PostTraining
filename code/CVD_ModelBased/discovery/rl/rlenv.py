#!/usr/bin/env python3
"""RL feasibility trial — the offline environment (no data access: everything comes from out/rl/table.json built by r01_table.py).

One episode: the policy sees one entity and a numbered menu of M candidate hypotheses (text only, no numbers), and names K of them to compute.
The environment then does what an analyst with the formula would do: of the K computed candidates it submits the KEEP with the largest region-D score
(P(decided) * |plug-in p - base|^2) with plug-in probabilities, and the episode reward is the sum of their held-out rewards r (Brier(base) - Brier(p) on the verdict; 0 if undecided).
So the policy is trained on exactly one decision: WHAT to compute under a budget. Everything after it is fixed and model-free."""
import os, re, json, random
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(os.path.dirname(HERE), "out", "rl") + "/"
M, K, KEEP = 40, 10, 6
SYSTEM = ("You plan a cohort study. You get one entity and a numbered list of candidate hypotheses. Each is either the size of one effect, or a comparison of two effects (which of the two is stronger). "
          "They will be computed in about 170,000 adults, and each conclusion is then checked in 330,000 other adults.\n"
          f"You can afford to compute only {K} of them. Pick the {K} that will pay off most. A hypothesis pays off when the check reaches a clear conclusion (an effect of at least a factor of 1.2 or 0.08 SD that is statistically very clear, "
          "or a precise finding of no effect) AND that conclusion is not simply what usually happens for that kind of hypothesis in this cohort. Hypotheses that cannot be decided (small groups, rare outcomes, weak effects) pay nothing; "
          "a confident conclusion that fails the check loses.\n"
          f"Reply with ONLY a JSON list of {K} different numbers from the list, for example [2,5,9,14,17,21,26,30,33,38].")
def est_core(e):
    t = e["type"]
    if t == "gen_out": return f"odds of {e['outcome']} per {e['variant']} allele"
    if t == "gen_bio": return f"{e['biomarker']} per {e['variant']} allele"
    if t == "rate": return f"new {e['outcome']} in {e['high']} vs {e['low']}"
    if t == "mean": return f"mean {e['var']} in {e['high']} vs {e['low']}"
    if t == "hr": return f"risk of {e['outcome']} by {e['exposure']}"
    if t == "drug_bio": return f"{e['biomarker']} change after starting {e['drug_class']}"
    return f"{e['outcome']} in starters of {e['class_a']} vs {e['class_b']}"
def pop(e):
    w = str(e.get("where", "all")); return "" if w in ("all", "None", "") else f" [{w}]"
def render(c):
    """one short line per candidate (no numbers): an effect, or a question which of two effects is stronger."""
    if c["form"] == "effect": return est_core(c["E"]) + pop(c["E"])
    a, b = c["A"], c["B"]; diff = sorted(k for k in set(a) | set(b) if k != "type" and a.get(k) != b.get(k))
    if diff == ["where"]: return f"{est_core(a)}: stronger in [{a.get('where')}] or [{b.get('where')}]?"
    if len(diff) == 1: k = diff[0]; return f"{est_core({**a, k: 'X'})}{pop(a)}: stronger for X={a[k]} or X={b[k]}?"
    return f"stronger: ({est_core(a)}{pop(a)}) or ({est_core(b)}{pop(b)})?"
_T = {}
def table():
    if not _T: _T.update(json.load(open(OUT + "table.json")))
    return _T
def entity_line(x, gene=None):
    k, e = x["kind"], x["entity"]
    if k == "gene": return f"genetic variant {e}" + (f" (gene {gene[e]})" if gene and gene.get(e) else "")
    if k == "drug": return f"drug class {e} (people who start it for the first time)"
    return f"condition {e}"
def make_tasks(split, n_menus, seed=0, m=M):
    """tasks for the problems of a split ('test' includes the extended test problems). Each: pid, the menu (indices into the problem's candidates) and the chat prompt."""
    T = table(); gene = json.load(open(OUT + "gene.json")) if os.path.exists(OUT + "gene.json") else {}; want = {"train": ("train",), "val": ("val",), "test": ("test", "test2")}[split]; tasks = []
    for pid in sorted(T):
        x = T[pid]
        if x["split"] not in want: continue
        rnd = random.Random(f"{seed}|{split}|{pid}"); n = len(x["cands"])
        for j in range(n_menus):
            idx = rnd.sample(range(n), min(m, n)); user = "Entity: " + entity_line(x, gene) + "\nCandidates:\n" + "\n".join(f"{i + 1}. {render(x['cands'][c]['claim'])}" for i, c in enumerate(idx)) + f"\n\nYour {K} numbers:"
            tasks.append(dict(tid=f"{pid}#{j}", pid=pid, cluster=x["cluster"], kind=x["kind"], menu=[[x["cands"][c]["r"], x["cands"][c]["score"]] for c in idx], idx=idx,
                              prompt=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]))
    return tasks
def parse(text, m):
    """the numbers the policy named: distinct, inside the menu, at most K, in the order given. None if there is no list at all."""
    g = re.search(r"\[([^\[\]]*)\]", text or "")
    if not g: return None
    out = []
    for t in re.findall(r"-?\d+", g.group(1)):
        i = int(t) - 1
        if 0 <= i < m and i not in out: out.append(i)
    return out[:K]
def value(picks, menu):
    """reward of computing `picks` (0-based): the KEEP with the largest region-D score are submitted."""
    return float(sum(menu[i][0] for i in sorted(picks, key=lambda i: -menu[i][1])[:KEEP]))
def reward(text, menu):
    """episode reward of a completion; a missing or short list is penalised (-3 for no list, -0.3 per missing pick)."""
    p = parse(text, len(menu))
    if p is None: return -3.0
    return value(p, menu) - 0.3 * (min(K, len(menu)) - len(p))
def oracle_picks(menu):
    """a best set in hindsight: the KEEP candidates with the largest positive r, plus fillers whose score is too low to displace them."""
    top = [i for i in sorted(range(len(menu)), key=lambda i: -menu[i][0]) if menu[i][0] > 0][:KEEP]; lo = min([menu[i][1] for i in top], default=0.0)
    fill = [i for i in sorted(range(len(menu)), key=lambda i: (menu[i][1] >= lo and len(top) == KEEP, -menu[i][0], menu[i][1])) if i not in top]
    if len(top) == KEEP: fill = [i for i in fill if menu[i][1] < lo] + [i for i in fill if menu[i][1] >= lo and menu[i][0] >= 0]
    return sorted((top + fill)[:min(K, len(menu))])
def baselines(tasks, train_tasks=None, seed=0):
    """per-task values of model-free policies: random (mean of 200 draws), formula on the whole menu (no budget), hindsight oracle; and, when training tasks are given, two learned model-free pickers."""
    rnd = random.Random(seed); out = {}
    out["random"] = [float(np.mean([value(rnd.sample(range(len(t["menu"])), min(K, len(t["menu"]))), t["menu"]) for _ in range(200)])) for t in tasks]
    out["no_budget_formula"] = [value(list(range(len(t["menu"]))), t["menu"]) for t in tasks]
    out["oracle"] = [value(oracle_picks(t["menu"]), t["menu"]) for t in tasks]
    return out
def boot(a, b, clusters, n=4000, seed=7):
    """mean(a - b) with a 95% cluster-bootstrap interval (clusters = entity clusters)."""
    d = np.array(a) - np.array(b); cl = np.array(clusters); keys = list(dict.fromkeys(cl)); ix = {c: np.where(cl == c)[0] for c in keys}; rng = np.random.default_rng(seed); bs = []
    for _ in range(n):
        s = np.concatenate([ix[keys[i]] for i in rng.integers(0, len(keys), len(keys))]); bs.append(d[s].mean())
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
