#!/usr/bin/env python3
"""PEG, perplexity-guided evidence generation (2026-12-15, request: a selection of the training evidence driven by perplexity or by
another data-driven pattern, as an algorithmic part of the post-training). Core functions, CPU only. One principle used twice: a model should be exactly as perplexed as the evidence.

The cohort releases a table of effects once. The table answers far more comparison questions than one trains on, so the training set is WRITTEN from it.
1 WHAT TO WRITE. Perplexity is read per PATTERN, on training entities the probing model has never seen.
  pattern    (question type, label): label = each of the two targets (one entity, two targets) | the fixed target (two entities) | the modifier (effect modification) |
             the target (single effect). Rule-defined, read from the question record.
  probe      the training entities are split in two halves by cluster. A probe model trained on questions of one half answers questions of the OTHER half.
             u(z) = mean of min(-log p(cohort direction), CLIP) over the probes of pattern z, position-free, shrunk to the mean of the question type (KAPPA
             pseudo-observations). exp(u) is the pattern's perplexity on entities not trained on (2 = guessing).
  allocate   share(z) = base(z) * [(1 - RHO) * u(z)^2 / mean(u^2) + RHO]; base = equal over types and equal over the patterns of a type; RHO = coverage floor.
  write      draw a pattern by share, then a question of it AT RANDOM (never by the perplexity of the single question: those are the exceptions).
2 WHAT TO LEARN. The released contrast d with standard error s gives the evidence's own belief, with the margin m of the answer rule:
  q(A, B, none) = P(D > m), P(D < -m), P(|D| <= m) and q_dir = P(D > 0) for D ~ N(d, s^2).
  hard      loss = -log p(answer by the rule)                                                  (ordinary supervised fine-tuning)
  evidence  loss = cross-entropy to q over the three letters + cross-entropy to q_dir between the two directions. Up to the entropy of the evidence, which does
            not depend on the model, this is log(perplexity of the model / perplexity of the evidence). Answers 'no clear difference' also teach a direction, and pairs that the rule
            leaves undecided can be used (universe(open_=True)).
Arms  POOL  equal per type from the existing question pool | GEN  written from the table with equal shares | PEG  written with the shares above."""
import json, os, math, hashlib, collections
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; RHO, KAPPA, CLIP, PROBES = 0.2, 10.0, 5.0, 16
def seed_int(*k): return int(hashlib.blake2b("|".join(map(str, k)).encode(), digest_size=6).hexdigest(), 16)
T2 = json.load(open(D + "out/rl/table2.json")); GENE = json.load(open(D + "out/rl/gene.json")); CL = {p: T2[p]["cluster"] for p in T2}
POOL = json.load(open(H + "suite_gpool.json")); SYS = POOL[0]["messages"][0]["content"]; TYPES = json.load(open(H + "out/g_types.json"))["types"]
def _block(path, start, end):
    s = open(path).read(); i = s.index(start); return s[i:s.index(end, i)]
_w = {"GENE": GENE}; exec(_block(D + "rl/r50_questions.py", "def ent(x)", "out = []"), _w)
_x = {"GENE": GENE}; exec(_block(D + "rl/r60_cross_questions.py", "def ename(x)", "idx = "), _x)
_r = {}; exec(_block(H + "s10_build_weaker.py", "RULES = [", "S = json.load"), _r); RULES = _r["RULES"]
def weaker(stem):
    hit = [(o, n) for o, n in RULES if o in stem]; assert len(hit) == 1; return stem.replace(*hit[0])
def Phi(x): return 0.5 * (1 + math.erf(x / math.sqrt(2)))
def belief(d, s, m):
    a, b = 1 - Phi((m - d) / s), Phi((-m - d) / s); return [a, b, max(0.0, 1 - a - b)], Phi(d / s)
def write(op, pol, fam, fixed, a, b, gold, d, s, m):
    """one comparison as the pool writes it; gold, d are for the order (a, b) and the wording 'stronger'"""
    if op == "row": stem, na, nb = _w["Q"][fam](T2[fixed], a, b); qid = f"{fixed}|{fam}|{a}|{b}"; ents = (fixed,); labels = (a, b)
    else: stem, na, nb = _x["Q"][fam](fixed), _x["ename"](T2[a]), _x["ename"](T2[b]); qid = f"X|{fam}|{fixed}|{a}|{b}"; ents = (a, b); labels = (fixed,)
    if pol == "wk": stem = weaker(stem); gold = {0: 1, 1: 0}.get(gold, gold); d = -d
    q3, qd = belief(d, s, m)
    u = stem + "\n\nOptions:\n" + "\n".join(f"{'ABC'[i]}. {o}" for i, o in enumerate((na, nb, "no clear difference"))) + "\n\nAnswer (A, B or C):"
    return dict(id=f"gp|{op}|{pol}|{qid}", set="kgen", messages=[dict(role="system", content=SYS), dict(role="user", content=u)], n_opt=3, gold=gold, swap=True, core=True,
                meta=dict(type=f"{op}|{pol}|{fam}", family=fam, pid=ents[0], ents=list(ents), labels=list(labels), q3=[round(v, 5) for v in q3], qd=round(qd, 5)))
def universe(open_=False):
    """all questions the released effects answer, in both wordings, plus the pool's effect-modification and single-effect questions (one-hot beliefs, a direction only when the
    answer has one). Pool questions keep their option order, text and answer (asserted). open_: also the pairs the rule leaves undecided (gold = -1)."""
    C = json.load(open(H + "out/k_closure.json")); P = {x["id"]: x for x in POOL}; U = []; same = 0
    order = {x["id"].split("|", 3)[3] for x in POOL if x["id"].startswith(("gp|row|", "gp|col|"))}
    for op, fam, fixed, a, b, g, d, s in C["q"] + (C["open"] if open_ else []):
        key = lambda u, v: f"{fixed}|{fam}|{u}|{v}" if op == "row" else f"X|{fam}|{fixed}|{u}|{v}"
        if key(b, a) in order or (key(a, b) not in order and seed_int("order", op, fam, fixed, a, b) % 2): a, b, g, d = b, a, {0: 1, 1: 0}.get(g, g), -d
        for pol in ("str", "wk"):
            if f"{op}|{pol}|{fam}" not in TYPES: continue
            x = write(op, pol, fam, fixed, a, b, g, d, s, C["margin"][fam])
            if x["id"] in P: assert g >= 0 and x["messages"] == P[x["id"]]["messages"][:2] and x["gold"] == P[x["id"]]["gold"], x["id"]; same += 1; x["meta"]["pool"] = True
            U.append(x)
    for x in POOL:
        op = x["meta"]["type"].split("|")[0]
        if op in ("con", "sgn"):
            g = x["gold"]; lab = x["meta"]["mod"] if op == "con" else x["id"].split("|")[-1]
            U.append(dict(x, set="kgen", messages=x["messages"][:2], meta=dict(x["meta"], ents=[x["meta"]["pid"]], labels=[lab], pool=True, q3=[float(k == g) for k in range(3)], qd=None if g == 2 else 1.0 - g)))
    assert len({x["id"] for x in U}) == len(U) and same == len(order) and all(T2[e]["split"] == "train" for x in U for e in x["meta"]["ents"]); return U
def patterns(U, keep=None):
    Z = collections.defaultdict(list)
    for i, x in enumerate(U):
        if keep is None or keep(x):
            for l in x["meta"]["labels"]: Z[(x["meta"]["type"], l)].append(i)
    return dict(Z)
def halves(seed):
    """the training entities in two halves by cluster, stratified by kind"""
    side = {}
    for kind in ("cond", "drug", "gene"):
        c = sorted({CL[p] for p in T2 if T2[p]["split"] == "train" and T2[p]["kind"] == kind} - set(side)); np.random.default_rng(seed_int("half", kind, seed)).shuffle(c)
        for k, v in enumerate(c): side[v] = k % 2
    return {p: side[CL[p]] for p in T2 if T2[p]["split"] == "train"}
def signal(Z, types, nll):
    """nll: {question index: clipped -log p(cohort direction)} -> u(z) for every pattern"""
    byt = collections.defaultdict(list)
    for i, v in nll.items(): byt[types[i]].append(v)
    allm = float(np.mean(list(nll.values()))); tm = {t: (sum(v) + KAPPA * allm) / (len(v) + KAPPA) for t, v in byt.items()}; out = {}
    for z, ix in Z.items(): v = [nll[i] for i in ix if i in nll]; out[z] = (sum(v) + KAPPA * tm.get(z[0], allm)) / (len(v) + KAPPA)
    return out
def select(n, seed, Z, u=None):
    """n distinct questions: equal over types and over the patterns of a type, tilted by u^2 when u is given"""
    rng = np.random.default_rng(seed_int("sel", n, seed)); zs = sorted(Z); nt = len({z[0] for z in zs}); nz = collections.Counter(z[0] for z in zs); base = np.array([1 / nt / nz[z[0]] for z in zs]); tilt = np.ones(len(zs))
    if u is not None: v = np.array([u[z] for z in zs]) ** 2; tilt = (1 - RHO) * v / np.average(v, weights=base) + RHO
    share = base * tilt; left = {}; taken = set(); out = []
    for z in zs: ix = np.array(Z[z]); rng.shuffle(ix); left[z] = list(ix)
    while len(out) < n:
        alive = np.array([bool(left[z]) for z in zs]); assert alive.any(), "not enough questions"; p = share * alive
        for j in rng.choice(len(zs), size=min(n - len(out), 512), p=p / p.sum()):
            L = left[zs[j]]
            while L and L[-1] in taken: L.pop()
            if L: i = int(L.pop()); taken.add(i); out.append(i)
    return out
def rows(U, ix): return [dict(id=U[i]["id"], type=U[i]["meta"]["type"], gold=U[i]["gold"], q3=U[i]["meta"]["q3"], qd=U[i]["meta"]["qd"], messages=U[i]["messages"]) for i in ix]
def direction_nll(name, items):
    """clipped -log p(cohort direction), position-free, from a d10_eval output"""
    d = json.load(open(H + f"out/{name}.json")); s0 = dict(zip(d["ids"], d["s0"])); o = {}
    for x in items: a, b = s0[x["id"]], d["s1"][x["id"]]; z = (a[0] - a[1] + b[0] - b[1]) / 2; o[x["id"]] = min(CLIP, float(np.logaddexp(0, -z if x["gold"] == 0 else z)))
    return o
