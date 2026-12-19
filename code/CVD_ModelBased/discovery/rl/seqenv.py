#!/usr/bin/env python3
"""RL trial v3 — the SEQUENTIAL environment: query one target, see its result in region D, decide the next one. Offline (reads out/rl/profiles.json only).

Score of a target for an entity (u): how far the entity's effect on that target is from what entities typically show on that target, in SD across entities (0 = typical). See r20_profiles.py.
What is rewarded: targets on which the entity is unusual EVEN FOR ITSELF. An entity has a general level (the median of its scores over all its targets: some conditions are followed by more of everything);
the reward of querying target j is   clip((uH_j - levelH)^2 - sH_j^2, -1, 9)   measured in a held-out region (H1 for training and validation, H2 for the test), i.e. the squared distance from the entity's own level,
corrected for noise so that chance deviations average to zero. Neither a target that is extreme for every entity nor an entity that is extreme on every target earns anything by itself.
What the policy sees after a query: the target's score in region D (one decimal). Episode: a menu of M targets, B queries, one at a time; return = sum of the rewards of the queried targets."""
import os, re, json, random
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.environ.get("RL_OUT") or (os.path.join(os.path.dirname(HERE), "out", "rl") + "/"); OUT = OUT if OUT.endswith("/") else OUT + "/"
PROFILES = os.environ.get("RL_PROFILES", "profiles.json"); TAG = os.environ.get("RL_TAG", "v3_"); M, B, SMAX, UCLIP = 40, 8, 1.0, 4.0
DESC = {"G2B": "baseline level of {t}", "G2D": "odds of {t}", "C2D": "later diagnosis of {t}", "C2B": "mean {t}", "B2C": "risk per SD of {t}", "G2C": "effect of variant {t}", "R2B": "change in {t}"}
_P = {}; _G = {}
def profiles():
    if not _P:
        _P.update(json.load(open(OUT + PROFILES))); g = OUT + "gene.json"; _G.update(json.load(open(g)) if os.path.exists(g) else {})
    return _P
def entity_line(x):
    k, e = x["kind"], x["entity"]
    if k == "gene": return f"genetic variant {e}" + (f" (gene {_G[e]})" if _G.get(e) else "")
    return f"drug class {e}" if k == "drug" else f"condition {e}"
def tdesc(fam, t): return DESC[fam].format(t=(f"{t} ({_G[t]})" if fam == "G2C" and _G.get(t) else t))
_TAU = {}
def _fit_tau():
    """per target (within a kind of entity): root mean square of (score - entity level) over the training entities, floored; computed once from region D."""
    import collections
    P = profiles(); acc = collections.defaultdict(list)
    for pid in P:
        if P[pid]["split"] != "train": continue
        m = menu_of(pid, scaled=False)
        if m is None: continue
        for f, t, u in zip(m["fam"], m["target"], m["uD"]): acc[f"{m['kind']}|{f}|{t}"].append((u - m["levelD"]) ** 2)
    _TAU.update({k: max(0.35, float(np.sqrt(np.mean(v)))) for k, v in acc.items() if len(v) >= 5})
def menu_of(pid, scaled=True):
    if scaled and not _TAU: _fit_tau()
    """the entity's usable targets with scores in D and both held-out regions; evaluation entities lose every target that is itself a training entity."""
    P = profiles(); x = P[pid]; train = {q.split("_", 1)[1] for q in P if P[q]["split"] == "train"}; own = "H2" if x["split"] == "test" else "H1"
    cs = [c for c in x["cands"] if all(k in c for k in ("uD", "sD", "uH1", "sH1", "uH2", "sH2")) and c["sD"] <= SMAX and (x["split"] == "train" or c["target"] not in train)]
    if len(cs) < 30: return None
    uD = np.clip([c["uD"] for c in cs], -UCLIP, UCLIP); out = {}; tau = np.array([_TAU.get(f"{x['kind']}|{c['fam']}|{c['target']}", 1.0) for c in cs]) if scaled else np.ones(len(cs))
    for r in ("H1", "H2"):
        uH = np.clip([c["u" + r] for c in cs], -UCLIP, UCLIP); lv = float(np.median(uH)); out[r] = np.clip(((uH - lv) / tau) ** 2 - (np.array([c["s" + r] for c in cs]) / tau) ** 2, -1.0, 9.0)
    lvD = float(np.median(uD))
    return dict(pid=pid, kind=x["kind"], cluster=x["cluster"], split=x["split"], fam=[c["fam"] for c in cs], target=[c["target"] for c in cs], uD=uD, zD=(uD - lvD) / tau, r=out[own], r_other=out["H1" if own == "H2" else "H2"], levelD=lvD, tau=tau)
def make_tasks(split, n_menus, seed=0, kinds=("cond", "gene")):
    P = profiles(); tasks = []
    for pid in sorted(P):
        if P[pid]["split"] != split or P[pid]["kind"] not in kinds: continue
        mn = menu_of(pid)
        if mn is None: continue
        rnd = random.Random(f"{seed}|{split}|{pid}"); n = len(mn["target"])
        for j in range(n_menus):
            ix = rnd.sample(range(n), min(M, n))
            tasks.append(dict(tid=f"{pid}#{j}", pid=pid, kind=mn["kind"], cluster=mn["cluster"], fam=[mn["fam"][i] for i in ix], target=[mn["target"][i] for i in ix], uD=[float(mn["uD"][i]) for i in ix], tau=[float(mn["tau"][i]) for i in ix], r=[float(mn["r"][i]) for i in ix], r_other=[float(mn["r_other"][i]) for i in ix]))
    return tasks
SYSTEM = ("You explore a cohort to find what is specific to one entity. You get a numbered list of targets. Querying a target reveals its SCORE for this entity: how far the entity's effect on that target is from what entities usually show on that target "
          "(in standard deviations across entities; 0 = usual, positive = stronger or higher than usual, negative = weaker or lower than usual).\n"
          "You have a limited number of queries, one at a time. You are paid for every queried target whose score is far from the entity's OWN general level, in either direction, as later confirmed in an independent population. "
          "The general level is the median score over all the entity's targets: some entities score high on almost everything, and that alone pays nothing. The pay grows with the squared distance from that level, measured against how much that target usually varies around entities' levels, "
          "so a target that swings widely for every entity is not worth more than a stable one; targets near the level pay nothing or slightly less than nothing.\n"
          "Use what the scores seen so far tell you about this entity to choose the next target. Reply with ONLY the number of the next target to query.")
def prompt(task, seen):
    """seen: list of menu indices already queried, in order."""
    x = profiles()[task["pid"]]; lines = [f"{i + 1}. {tdesc(f, t)}" for i, (f, t) in enumerate(zip(task["fam"], task["target"])) if i not in seen]      # only what can still be queried, with the original numbers
    hist = "\n".join(f"{i + 1}. {tdesc(task['fam'][i], task['target'][i])}: score {task['uD'][i]:+.1f}" for i in seen) if seen else "(nothing yet)"
    user = f"Entity: {entity_line(x)}\nQueried so far (target: score):\n{hist}\n\nTargets not yet queried:\n" + "\n".join(lines) + f"\n\nQueries left: {B - len(seen)}. Number of the next target:"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
def parse(text, task, seen):
    """the first valid, not yet queried target number in the reply, or None."""
    for t in re.findall(r"\d+", text or ""):
        i = int(t) - 1
        if 0 <= i < len(task["target"]) and i not in seen: return i
    return None
def soft_best(task, seen, rnd, temp=1.5, top=5):
    """a good next query in hindsight, not always the single best: one of the `top` remaining targets with the largest reward, drawn with probability proportional to exp(reward / temp)."""
    left = sorted([i for i in range(len(task["target"])) if i not in seen], key=lambda i: -task["r"][i])[:top]; w = np.exp((np.array([task["r"][i] for i in left]) - task["r"][left[0]]) / temp); return left[int(rnd.choices(range(len(left)), weights=list(w))[0])]
def states(tasks, seed=0, per_task=2):
    """training states: histories produced by good play (soft_best) or by random play, at every position of the episode."""
    out = []
    for t in tasks:
        for k in range(per_task):
            rnd = random.Random(f"{seed}|{t['tid']}|{k}"); seen = []
            for step in range(B):
                out.append(dict(task=t, seen=list(seen))); seen.append(soft_best(t, seen, rnd) if k % 2 == 0 else pol_random(t, seen, rnd))
    return out
def boot(a, b, clusters, n=4000, seed=7):
    d = np.array(a) - np.array(b); cl = np.array(clusters); keys = list(dict.fromkeys(cl)); ix = {c: np.where(cl == c)[0] for c in keys}; rng = np.random.default_rng(seed); bs = []
    for _ in range(n):
        s = np.concatenate([ix[keys[i]] for i in rng.integers(0, len(keys), len(keys))]); bs.append(d[s].mean())
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
# ------------------------------------------------------------------ model-free policies (also used as reference and as behaviour policies)
class Stats:
    """what can be learned from the training entities without a language model: per target the mean reward, and the joint behaviour of the centred scores (for predicting unseen targets from seen ones)."""
    def __init__(self, kinds=("cond", "gene")):
        P = profiles(); self.kinds = {}
        for kind in kinds:
            ms = [menu_of(p) for p in sorted(P) if P[p]["split"] == "train" and P[p]["kind"] == kind]; ms = [m for m in ms if m]
            keys = sorted({(f, t) for m in ms for f, t in zip(m["fam"], m["target"])}); kix = {k: i for i, k in enumerate(keys)}; W = np.full((len(ms), len(keys)), np.nan); R = np.full((len(ms), len(keys)), np.nan)
            for a, m in enumerate(ms):
                for f, t, u, r in zip(m["fam"], m["target"], m["zD"], m["r"]): W[a, kix[(f, t)]] = u; R[a, kix[(f, t)]] = r
            self.kinds[kind] = dict(kix=kix, W=np.nan_to_num(W), rmean=np.nan_to_num(np.nanmean(R, axis=0)), wvar=np.nan_to_num(np.nanvar(W, axis=0)), n=len(ms))
    def cols(self, task): k = self.kinds[task["kind"]]; return [k["kix"].get((f, t), -1) for f, t in zip(task["fam"], task["target"])]
def pol_random(task, seen, rnd, st=None): return rnd.choice([i for i in range(len(task["target"])) if i not in seen])
def pol_static(task, seen, rnd, st):
    k = st.kinds[task["kind"]]; c = st.cols(task); left = [i for i in range(len(c)) if i not in seen]; return max(left, key=lambda i: (k["rmean"][c[i]] if c[i] >= 0 else 0.0, rnd.random()))
def pol_adaptive(task, seen, rnd, st, lam=3.0):
    """ridge on the training entities: centred scores of the seen targets -> centred scores of the unseen ones; query the largest predicted squared distance plus what the prediction leaves unexplained."""
    k = st.kinds[task["kind"]]; c = st.cols(task); left = [i for i in range(len(c)) if i not in seen]
    if len(seen) < 2: return max(left, key=lambda i: ((k["wvar"][c[i]] if c[i] >= 0 else 1.0), rnd.random()))
    lv = float(np.median([task["uD"][i] for i in seen])); so = [i for i in seen if c[i] >= 0]; lo = [i for i in left if c[i] >= 0]
    if not so or not lo: return rnd.choice(left)
    X = k["W"][:, [c[i] for i in so]]; Y = k["W"][:, [c[i] for i in lo]]; Wt = np.linalg.solve(X.T @ X + lam * np.eye(len(so)), X.T @ Y); pred = ((np.array([task["uD"][i] for i in so]) - lv) / np.array([task["tau"][i] for i in so])) @ Wt; rv = ((Y - X @ Wt) ** 2).mean(axis=0)
    return lo[int(np.argmax(pred ** 2 + rv))]
def rollout(task, pol, st=None, seed=0):
    rnd = random.Random(f"{seed}|{task['tid']}"); seen = []
    for _ in range(min(B, len(task["target"]))): seen.append(pol(task, seen, rnd, st))
    return seen, float(sum(task["r"][i] for i in seen))
def references(tasks, st, nrand=50):
    out = {"random": [float(np.mean([rollout(t, pol_random, seed=s)[1] for s in range(nrand)])) for t in tasks], "static_mean": [rollout(t, pol_static, st)[1] for t in tasks], "adaptive_ridge": [rollout(t, pol_adaptive, st)[1] for t in tasks]}
    out["other_region"] = [float(sum(t["r"][i] for i in np.argsort(-np.array(t["r_other"]))[:B])) for t in tasks]; out["oracle"] = [float(np.sort(t["r"])[-B:].sum()) for t in tasks]
    lv = [float(np.median(t["uD"])) for t in tasks]; out["see_all_D"] = [float(sum(t["r"][i] for i in np.argsort(-((np.array(t["uD"]) - l) / np.array(t["tau"])) ** 2)[:B])) for t, l in zip(tasks, lv)]
    return out
