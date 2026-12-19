#!/usr/bin/env python3
"""Multi-hop bridge questions whose every hop is a cohort finding (2026-12-18).

Request 2026-12-18: more question types for drug discovery, drug repurposing and clinical outcome, with more hops and more open answers, following the
multi-hop construction of the KG-harness project (a path from a named start entity through HIDDEN intermediate entities to one answer entity, the intermediates
referred to only by their relation to the previous hop, a leak check, and a test that the question cannot be answered by skipping a hop).
Differences from KG-harness: no language model writes or screens a question (every type is a rule), and every hop is decided by real cohort estimates, not by
one sentence of an abstract. Real data only, aggregates only: this script reads effect tables, never patient records.

A CHAIN  start entity s  --step 1 over a named panel P1 (3 members)-->  hidden bridge b1  [--step 2 over a named panel P2--> hidden bridge b2]
         --last step over K = 4 options-->  answer.
  A step takes the member with the STRONGEST effect. It exists only if that member is clearly stronger than every other member under the cohort's own rule:
    UK Biobank  the judge's contrast verdict over the two held-out regions (dv_spec.verdict, the rule of r50_questions.py)
    FinnGen     |z| >= 3 for the difference of |log HR| (the rule of e31_finngen_bank.py), nested endpoints never meet (HR above 20, or one code prefixes the other)
  Every hop is needed (the analogue of the KG-harness shortcut probe, here by construction): EVERY member of a panel, taken as the bridge instead, leads to
  its own clear winner at the next step, and these winners all differ. So the answer identifies the whole path, and a reader who skips a hop is right by luck only.
STEPS (rule-defined; the type of a question is its sequence of steps, e.g. R2B>B2C')
  UK Biobank  G2B variant -> biomarker it shifts most | G2D variant -> condition it is tied to most | R2B drug class -> measurement it changes most after the
              first prescription | C2B condition -> measurement that differs most | C2D condition -> new diagnosis with the highest rate ratio | B2C condition
              -> biomarker that predicts it most | G2C condition -> variant tied to it most | and, read from the other side, G2B' biomarker -> variant,
              R2B' measurement -> drug class, C2B' measurement -> condition, C2D' later diagnosis -> earlier condition, B2C' biomarker -> condition.
  FinnGen     M2D medication -> later diagnosis | D2D diagnosis -> later diagnosis | D2D' later diagnosis -> earlier diagnosis | M2D' later diagnosis -> medication.
  A step never follows its own reverse. USE of a question (rule): 'Target discovery' if a variant is on the chain, else 'Drug repurposing' if a drug class or
  a medication is on it, else 'Clinical outcome'.
ENTITY SPLIT (UK Biobank)  bank 'held': the start is a validation or test entity and no training entity is named or hidden anywhere in the question.
              bank 'train': every entity is a training entity. FinnGen is one external bank (no model was trained on it).
FORMS of one chain
  chain   the question with K lettered options                                                   (letter, chance 1/K)
  know    the same, the start hidden behind a knowledge clue of gq3_spec.py (one more hop)         (letter)
  hop     the single steps asked alone: step 1 over its panel, each later step with EVERY panel member named as its start. These give the accuracy of each hop,
          and what the model's own single answers would give if composed by rule                   (letter)
  open    no options at the last step: the model names each bridge and the answer in free text     (gen; the bridge is checked against the panel, the answer by
          the percentile of the named entity among all candidates of the true bridge, 50 = a random candidate)
REFERENCES written into every chain item: 'shortcut' = the option that is strongest on average over the members of the last panel (skips the earlier hops),
'blind' = the answer that follows from the TYPICAL first bridge, the panel member that is most often strongest among other entities of the same kind
(UK Biobank held bank: among training entities; UK Biobank train bank and FinnGen: among the other starts). The blind rule ignores which entity is asked and
is given the true later hops, so it bounds every entity-blind strategy from above.
BALANCE (rule): in every bank and hop count, half of the chains have the typical first bridge and half do not (all chains of the rarer kind are kept, the same
number of the other kind is drawn with a fixed hash order). The blind rule therefore scores 50 by construction, against 25 for a random letter.
Caps (seeded, no model output used): per start and type at most 3 + 3 two-hop and 2 + 2 three-hop chains (typical + not typical), at most 2 with the same first bridge.
Output: multihop/suite_mh.json (format of drugbench/db_eval.py), multihop/suite_mh_train.json (bank 'train', for later training), multihop/out/bank_info.json
Usage: python mh10_build.py"""
import csv, glob, hashlib, json, math, os, random, sys, collections, itertools
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; B = os.path.dirname(HERE.rstrip("/")) + "/"; DS = B + "downstream/"
D = "/path/to/workspace/CVD_ModelBased/discovery/"; TB = "/path/to/workspace/CVD_ModelBased/toolbox/"
sys.path.insert(0, D); import dv_spec as S
sys.path.insert(0, TB); import gq3_spec as G3
K_OPT, PANEL, CAP2, CAP3, SAME_BRIDGE, TRIES, TOP = 4, 3, 3, 2, 2, 160, 3          # CAP = chains per start, type and kind of first bridge (typical / not typical)
LET = "ABCDEFGHIJ"
def hsh(s): return hashlib.blake2b(s.encode(), digest_size=6).hexdigest()

# ---------------------------------------------------------------- UK Biobank store
class UKB:
    name = "ukb"
    COHORT = "a UK population cohort of about 500,000 middle-aged adults with linked hospital and primary-care records"
    STEPS = {"G2B": ("var", "bio", "G2B", 1), "G2D": ("var", "cond", "G2D", 1), "R2B": ("drug", "bio", "R2B", 1), "C2B": ("cond", "bio", "C2B", 1),
             "C2D": ("cond", "cond", "C2D", 1), "B2C": ("cond", "bio", "B2C", 1), "G2C": ("cond", "var", "G2C", 1),
             "G2B'": ("bio", "var", "G2B", 0), "R2B'": ("bio", "drug", "R2B", 0), "C2B'": ("bio", "cond", "C2B", 0), "C2D'": ("cond", "cond", "C2D", 0), "B2C'": ("bio", "cond", "B2C", 0)}
    REVERSE = {"G2B": "G2B'", "R2B": "R2B'", "C2B": "C2B'", "C2D": "C2D'", "B2C": "B2C'", "G2D": "G2C", "G2C": "G2D"}
    DESC = {"G2B": "the biomarker it shifts most", "G2D": "the condition it is tied to most", "R2B": "the measurement it changes most", "C2B": "the measurement that differs most in it",
            "C2D": "the new diagnosis that follows it most", "B2C": "the biomarker that predicts it most", "G2C": "the variant tied to it most", "G2B'": "the variant that shifts it most",
            "R2B'": "the drug class that changes it most", "C2B'": "the condition in which it differs most", "C2D'": "the earlier condition that raises it most", "B2C'": "the condition it predicts most"}
    SEL = {"G2B": "Each extra copy of the counted allele of {X} shifts baseline biomarkers. Among {L}, take the biomarker on which the per-allele effect is largest in absolute size (in SD units).",
           "G2D": "Each extra copy of the counted allele of {X} changes the odds of having a condition. Among {L}, take the condition with which the variant is tied most strongly (per-allele odds ratio furthest from 1).",
           "R2B": "Consider first-time starters of {X}. Among {L}, take the primary-care measurement that changes most after the first prescription, relative to matched people who did not start the drug (in SD units, absolute size).",
           "C2B": "Compare adults with a history of {X} with adults without it. Among {L}, take the measurement that differs most between the two groups (standardised mean difference, absolute size). A name ending in _pslope6 is the yearly trend of that measurement in primary care.",
           "C2D": "Compare adults who already had {X} at baseline with adults who had not. Among {L}, take the NEW diagnosis after baseline whose age- and sex-standardised rate ratio is furthest from 1.",
           "B2C": "Consider new diagnoses of {X} after baseline. Among {L}, take the baseline biomarker that predicts them most strongly (hazard ratio per SD furthest from 1, adjusted for age and sex).",
           "G2C": "Consider {X}. Among {L}, take the genetic variant that is tied to it most strongly (per-allele odds ratio furthest from 1).",
           "G2B'": "Consider {X} as a baseline biomarker. Among {L}, take the genetic variant whose per-allele effect on it is largest in absolute size (in SD units).",
           "R2B'": "Consider {X} as a primary-care measurement. Among {L}, take the drug class after whose first prescription it changes most, relative to matched people who did not start the drug (in SD units, absolute size).",
           "C2B'": "Consider {X} as a measurement. Among {L}, take the condition for which a history of the condition goes with the largest standardised mean difference in it (absolute size).",
           "C2D'": "Consider NEW diagnoses of {X} after baseline. Among {L}, take the pre-existing condition for which the age- and sex-standardised rate ratio (adults who had the condition at baseline versus adults who had not) is furthest from 1.",
           "B2C'": "Consider {X} as a baseline biomarker. Among {L}, take the condition that it predicts most strongly as a new diagnosis after baseline (hazard ratio per SD furthest from 1, adjusted for age and sex)."}
    KW = {"var": "a genetic variant", "drug": "a drug class", "cond": "a condition", "bio": "a measurement"}
    REF = {"var": "the variant", "drug": "the drug class", "cond": "the condition", "bio": "the measurement"}
    PL = {"cond": "conditions recorded in the cohort", "drug": "drug classes prescribed in primary care", "bio": "routinely measured biomarkers"}
    PRE = {"cond": "C_", "var": "G_", "drug": "R_"}
    def __init__(self):
        G = json.load(open(D + "out/rl/grid.json")); self.T2 = T2 = json.load(open(D + "out/rl/table2.json")); self.GENE = json.load(open(D + "out/rl/gene.json")); J = D + "out/judge/"
        def held(fold, e):
            f = J + fold + "/" + hashlib.blake2b(S.ekey(e).encode(), digest_size=12).hexdigest() + ".json"
            if not os.path.exists(f): return None
            x = json.load(open(f))["x"]; return tuple(x) if x else None
        self.ENT = {v["entity"]: (p, {"gene": "var"}.get(v["kind"], v["kind"]), v["split"], v["cluster"]) for p, v in T2.items()}; assert len(self.ENT) == len(T2)
        self.CELL = {}; self.FWD = collections.defaultdict(dict); self.INV = collections.defaultdict(dict); self._c = {}
        for pid in sorted(G):
            for c in G[pid]:
                e = c["claim"]["E"]; h1, h2 = held("H1", e), held("H2", e)
                if not (h1 and h2): continue
                k = (pid, c["fam"], c["target"]); self.CELL[k] = (e, h1, h2, abs(S.ivw([h1, h2])[0]))
                self.FWD[(pid, c["fam"])][c["target"]] = k; self.INV[(c["fam"], c["target"])][T2[pid]["entity"]] = k
    def cands(self, step, name):
        src, dst, fam, fwd = self.STEPS[step]
        return dict(self.FWD.get((self.PRE[src] + name, fam), {})) if fwd else dict(self.INV.get((fam, name), {}))
    def cmp(self, a, b):
        if (a, b) not in self._c:
            ca, cb = self.CELL[a], self.CELL[b]; v = S.verdict(dict(form="contrast", A=ca[0], B=cb[0]), {"H1": [ca[1], cb[1]], "H2": [ca[2], cb[2]]})[0]
            r = 1 if v == 0 else (-1 if v == 1 else 0); self._c[(a, b)] = r; self._c[(b, a)] = -r
        return self._c[(a, b)]
    def size(self, k): return self.CELL[k][3]
    def clash(self, u, v): return u == v
    def split(self, n): return self.ENT[n][2] if n in self.ENT else None
    def allowed(self, n, bank): s = self.split(n); return s is None or ((s == "train") == (bank == "train"))
    def starts(self, bank): return sorted(n for n, (p, k, s, c) in self.ENT.items() if (s == "train") == (bank == "train"))
    def kind(self, n): return self.ENT[n][1]
    def cluster(self, n): return self.ENT[n][3]
    def show(self, kind, n): return f"{n} (gene {self.GENE[n]})" if kind == "var" and self.GENE.get(n) else n
    def named(self, kind, n): return {"var": "the genetic variant ", "drug": "the drug class ", "cond": "the condition ", "bio": ""}[kind] + self.show(kind, n)
    def clue(self, kind, n):
        if kind == "drug": c = G3.CCLUE.get(n); return c
        if kind == "cond": c = G3.DCLUE.get(n); return c if isinstance(c, str) else None
        g = [k for k in G3.KG if [r for r, gn in self.GENE.items() if gn == k] == [n]]      # a gene with exactly one genotyped variant
        return f"the one variant genotyped in {G3.KG[g[0]][2]}" if g else None
    def use(self, kinds): return "Target discovery" if "var" in kinds else ("Drug repurposing" if "drug" in kinds else "Clinical outcome")
    TAIL = " No data are available. Answer from your knowledge of what large population cohorts show."

# ---------------------------------------------------------------- FinnGen store (public Risteys aggregates)
class FIN:
    name = "fin"
    COHORT = "FinnGen (about 400,000 adults in Finland whose national hospital, cause-of-death and medication registries are linked to the study)"
    STEPS = {"M2D": ("med", "dx", "X", 1), "D2D": ("dx", "dx", "X", 1), "D2D'": ("dx", "dx", "X", 0), "M2D'": ("dx", "med", "X", 0)}
    REVERSE = {"M2D": "M2D'", "D2D": "D2D'"}
    DESC = {"M2D": "the later diagnosis it is tied to most", "D2D": "the later diagnosis that follows it most", "D2D'": "the earlier diagnosis that raises it most", "M2D'": "the medication tied to it most"}
    _M = "Cox model with the first use or first diagnosis as a time-varying exposure, adjusted for birth year and sex"
    SEL = {"M2D": "Compare people after their first registered use of {X} (purchase or reimbursement register) with people who have not used it (" + _M + "). Among {L}, take the later diagnosis whose hazard ratio is furthest from 1.",
           "D2D": "Compare people after a first diagnosis of {X} with people who have not had it (" + _M + "). Among {L}, take the later diagnosis whose hazard ratio is furthest from 1.",
           "D2D'": "Consider later diagnoses of {X}. Among {L}, take the earlier diagnosis for which the hazard ratio for it (people after a first diagnosis of the earlier condition versus people who have not had it; " + _M + ") is furthest from 1.",
           "M2D'": "Consider later diagnoses of {X}. Among {L}, take the medication for which the hazard ratio for it (people after their first registered use versus people who have not used the medication; " + _M + ") is furthest from 1."}
    KW = {"med": "a medication", "dx": "a diagnosis"}; REF = {"med": "the medication", "dx": "the condition"}; PL = {"dx": "diagnoses recorded in the registries"}
    def __init__(self):
        E = DS + "ext/finngen_r10/"; ED = DS + "ext/finngen_r10_drug/"
        SEL = dict(l.rstrip("\n").split("\t") for l in open(E + "endpoints_selected.tsv")); self.PRIOR = set(SEL); SEL.update(dict(l.rstrip("\n").split("\t") for l in open(ED + "dx_added.tsv")))
        self.DX = {k: v.strip(" ,") for k, v in SEL.items()}
        self.MED = dict(RX_STATIN="statin medication", RX_ANTIHYP="antihypertensive medication", RX_CODEINE_TRAMADOL="codeine or tramadol", RX_PARACETAMOL_NSAID="paracetamol or NSAID medication",
                        RX_N05C="hypnotics and sedatives", RX_CROHN_1STLINE="first-line medication for Crohn's disease", RX_CROHN_2NDLINE="second-line medication for Crohn's disease",
                        RX_GLUCOSAMINE="glucosamine", RX_INFERTILITY="medical treatment for female infertility", RX_RHEUMA_BIOLOGICAL="biological medication for rheumatic disease",
                        ANTIDEPRESSANTS="antidepressant medication", KELA_DIAB_INSUL_EXMORE="insulin treatment for diabetes", I9_E_DRONE="dronedarone")       # the rule and names of e35_finngen_drug_bank.py
        self.CELL = {}; self.RAW = {}; self.FWD = collections.defaultdict(dict); self.INV = collections.defaultdict(dict)
        for f in sorted(glob.glob(E + "*.csv") + glob.glob(ED + "*.csv") + glob.glob(ED + "dx/*.csv")):
            for x in csv.DictReader(open(f)):
                if x["hr_lag"] != "0": continue
                p, o = x["prior_name"], x["outcome_name"]
                if p == o or not ((p in self.MED or p in self.DX) and o in self.DX): continue
                try: hr, lo, hi, n = float(x["hr"]), float(x["ci_min"]), float(x["ci_max"]), float(x["N"] or 0)
                except ValueError: continue
                self.RAW[(p, o)] = hr
                if not (0.02 < hr < 50 and lo > 0 and math.isfinite(hi) and n >= 50): continue
                se = (math.log(hi) - math.log(lo)) / 3.92
                if 0 < se <= 0.5: self.CELL[(p, o)] = (abs(math.log(hr)), se); self.FWD[p][o] = (p, o); self.INV[o][p] = (p, o)
    def cands(self, step, name):
        src, dst, fam, fwd = self.STEPS[step]; c = self.FWD.get(name, {}) if fwd else self.INV.get(name, {})
        return {n: k for n, k in c.items() if (n in self.MED) == (dst == "med") and not self.clash(n, name)}
    def cmp(self, a, b): ca, cb = self.CELL[a], self.CELL[b]; z = (ca[0] - cb[0]) / math.hypot(ca[1], cb[1]); return 1 if z >= 3 else (-1 if z <= -3 else 0)
    def size(self, k): return self.CELL[k][0]
    def clash(self, u, v): return u == v or u.startswith(v) or v.startswith(u) or self.RAW.get((u, v), 1) > 20 or self.RAW.get((v, u), 1) > 20
    def split(self, n): return None
    def allowed(self, n, bank): return True
    def starts(self, bank): return sorted(self.MED) + sorted(n for n in self.PRIOR if n in self.FWD)
    def kind(self, n): return "med" if n in self.MED else "dx"
    def cluster(self, n): return n
    def show(self, kind, n): return self.MED[n] if kind == "med" else self.DX[n]
    def named(self, kind, n): return self.show(kind, n)
    def clue(self, kind, n): return None
    def use(self, kinds): return "Drug repurposing" if "med" in kinds else "Clinical outcome"
    TAIL = " No data are available. Answer from your knowledge of what large population registries show."

# ---------------------------------------------------------------- chains
def winner(st, keys):
    for n in keys:
        if all(st.cmp(keys[n], keys[m]) == 1 for m in keys if m != n): return n
    return None
def signatures(st, n):
    out = []
    def grow(seq):
        if len(seq) == n: out.append(tuple(seq)); return
        for s, (src, dst, fam, fwd) in st.STEPS.items():
            if src != st.STEPS[seq[-1]][1] or st.REVERSE.get(seq[-1]) == s or st.REVERSE.get(s) == seq[-1]: continue
            grow(seq + [s])
    for s, (src, dst, fam, fwd) in st.STEPS.items():
        if fwd and src != "bio": grow([s])
    return out
def step_cands(st, step, src, bank, ban):
    """members a step can choose from: allowed in this bank, not the banned names, and not clashing with them"""
    return {n: k for n, k in st.cands(step, src).items() if st.allowed(n, bank) and not any(st.clash(n, b) for b in ban)}
def free(st, names): return not any(st.clash(a, b) for a, b in itertools.combinations(names, 2))
def last_step(st, step, members, bank, ban, rng, k=K_OPT):
    """k options for a step such that EVERY member, taken as the start of the step, has a clear winner among them and the winners all differ. -> (options, {member: winner})"""
    C = {m: step_cands(st, step, m, bank, ban) for m in members}; common = sorted(set.intersection(*(set(c) for c in C.values())) - set(members))
    if len(common) < k: return None
    rank = {m: sorted(common, key=lambda n: -st.size(C[m][n])) for m in members}
    for combo in itertools.product(*(rank[m][:TOP] for m in members)):
        if len(set(combo)) < len(members) or not free(st, combo): continue
        rest = [n for n in common if n not in combo]
        if len(rest) < k - len(members): continue
        for _ in range(3 if k > len(members) else 1):
            o = list(combo) + rng.sample(rest, k - len(members))
            if not free(st, o): continue
            w = {m: winner(st, {n: C[m][n] for n in o}) for m in members}
            if all(w[m] == c for m, c in zip(members, combo)): return o, w
    return None
def typical(st, bank, s, step, panel):
    """the panel member that is most often strongest among the reference entities of the same kind (None without a reference entity)"""
    refs = st.starts("train") if st.name == "ukb" else st.starts(bank); votes = collections.Counter()
    for e in refs:
        if e == s or st.kind(e) != st.kind(s): continue
        ce = st.cands(step, e)
        if all(p in ce for p in panel): votes[max(sorted(panel), key=lambda p: st.size(ce[p]))] += 1
    return max(sorted(votes), key=lambda p: votes[p]) if votes else None
def universe(st, step, members): return {m: [n for n, k in sorted(st.cands(step, m).items(), key=lambda t: (-st.size(t[1]), t[0])) if not st.clash(n, m)] for m in members}
def chains(st, bank, n_hops):
    out = []; stat = collections.Counter()
    for sig in signatures(st, n_hops):
        for s in st.starts(bank):
            if st.kind(s) != st.STEPS[sig[0]][0]: continue
            rng = random.Random(f"{st.name}|{bank}|{'>'.join(sig)}|{s}"); C1 = step_cands(st, sig[0], s, bank, [s])
            ok1 = sorted(m for m in C1 if len(step_cands(st, sig[1], m, bank, [s])) >= (K_OPT if n_hops == 2 else PANEL))
            if len(ok1) < PANEL: stat["start has no panel"] += 1; continue
            got = []; seen = set(); per_bridge = collections.Counter(); per_kind = collections.Counter(); cap = CAP2 if n_hops == 2 else CAP3
            for _ in range(TRIES):
                if len(got) >= 2 * cap: break
                P1 = rng.sample(ok1, PANEL)
                if frozenset(P1) in seen or not free(st, P1): continue
                seen.add(frozenset(P1)); b1 = winner(st, {m: C1[m] for m in P1})
                if b1 is None or per_bridge[b1] >= SAME_BRIDGE: continue
                typ = typical(st, bank, s, sig[0], P1)
                if typ is None or per_kind[typ == b1] >= cap: continue
                r = last_step(st, sig[1], P1, bank, [s], rng, k=(K_OPT if n_hops == 2 else PANEL))
                if not r: continue
                if n_hops == 2:
                    o, alt = r; c = dict(panels=[P1], bridges=[b1], opts=o, gold=alt[b1], alts=[alt], blind=alt[typ], universe=universe(st, sig[1], P1))
                else:
                    P2, alt1 = r; r2 = last_step(st, sig[2], P2, bank, [s] + P1, rng)
                    if not r2: continue
                    o, alt2 = r2; c = dict(panels=[P1, P2], bridges=[b1, alt1[b1]], opts=o, gold=alt2[alt1[b1]], alts=[alt1, alt2], blind=alt2[alt1[typ]], universe=universe(st, sig[2], P2))
                got.append(dict(c, sig=sig, start=s, typical=typ)); per_bridge[b1] += 1; per_kind[typ == b1] += 1
            stat[">".join(sig)] += len(got); out += got
    # balance: as many chains with the typical first bridge as without, by a fixed hash order
    A = sorted((c for c in out if c["typical"] == c["bridges"][0]), key=lambda c: hsh(f"{c['start']}|{c['sig']}|{c['panels']}")); Bn = sorted((c for c in out if c["typical"] != c["bridges"][0]), key=lambda c: hsh(f"{c['start']}|{c['sig']}|{c['panels']}"))
    n = min(len(A), len(Bn)); stat["before balance: typical / not typical"] = f"{len(A)} / {len(Bn)}"; keep = A[:n] + Bn[:n]
    keep.sort(key=lambda c: (">".join(c["sig"]), c["start"], hsh(str(c["panels"])))); return keep, stat

# ---------------------------------------------------------------- wording
def listing(st, kind, names): t = [st.show(kind, n) for n in names]; return ", ".join(t[:-1]) + " and " + t[-1]
def header(st, c):
    kinds = [st.STEPS[c["sig"][0]][0]] + [st.STEPS[s][1] for s in c["sig"]]
    return f"{st.use(kinds)}. A chain of findings in {st.COHORT}: {st.KW[kinds[0]]}, then " + ", then ".join(st.DESC[s] for s in c["sig"]) + "." + st.TAIL
def mc(stem, options): return stem + "\n\nOptions:\n" + "\n".join(f"{LET[i]}. {o}" for i, o in enumerate(options)) + "\n\nAnswer (one letter):"
def order(key, names): return sorted(names, key=lambda n: hsh(key + "|" + n))
def chain_text(st, c, start_text=None, open_form=False):
    sig = c["sig"]; kinds = [st.STEPS[sig[0]][0]] + [st.STEPS[s][1] for s in sig]; L = [header(st, c), ""]
    for i, s in enumerate(sig):
        x = (start_text or st.named(kinds[0], c["start"])) if i == 0 else f"{st.REF[kinds[i]]} from step {i}"
        if i < len(sig) - 1: L.append(f"Step {i + 1}. " + st.SEL[s].format(X=x, L=listing(st, kinds[i + 1], c["panels"][i])) + " Keep it in mind without naming it.")
        elif not open_form: L.append(f"Step {i + 1}. " + st.SEL[s].format(X=x, L="the options below") + " Which option is it?")
        else: L.append(f"Step {i + 1}. " + st.SEL[s].format(X=x, L="all " + st.PL[kinds[-1]]) + " Name it.")
    return "\n".join(L)
def items_of(st, bank, c, n):
    sig = c["sig"]; sg = ">".join(sig); kinds = [st.STEPS[sig[0]][0]] + [st.STEPS[s][1] for s in sig]; nh = len(sig); cid = f"{st.name}|{bank}|{sg}|{c['start']}|{n}"
    opts = order(cid, c["opts"]); show_o = [st.show(kinds[-1], o) for o in opts]; P = [order(cid + f"|p{i}", p) for i, p in enumerate(c["panels"])]; c = dict(c, panels=P)
    mean_size = {o: 0.0 for o in opts}
    for m in P[-1]:
        cm = step_cands(st, sig[-1], m, bank, [])
        for o in opts: mean_size[o] += st.size(cm[o])
    meta = dict(cohort=st.name, bank=bank, sig=sg, hops=nh, use=st.use(kinds), start=c["start"], start_kind=kinds[0], split=st.split(c["start"]), cluster=st.cluster(c["start"]), chain=cid,
                panels=P, bridges=c["bridges"], opts=opts, gold_name=c["gold"], alts=c["alts"], shortcut=opts.index(max(opts, key=lambda o: mean_size[o])), blind=opts.index(c["blind"]), typical=c["typical"], answer_kind=kinds[-1])
    base = dict(bench="Multi-hop cohort chains", labels=list(LET[:K_OPT]), scorer="acc", max_new=0)
    out = [dict(base, id=f"mh|chain|{cid}", task=f"{st.name}/{nh}hop/chain", mode="letter", user=mc(chain_text(st, c), show_o), gold=opts.index(c["gold"]), meta=dict(meta, form="chain"))]
    cl = st.clue(kinds[0], c["start"])
    if cl and bank != "train": out.append(dict(base, id=f"mh|know|{cid}", task=f"{st.name}/{nh}hop/know", mode="letter", user=mc(chain_text(st, c, start_text=cl), show_o), gold=opts.index(c["gold"]), meta=dict(meta, form="know")))
    # single steps: step 1 over its panel; every later step with each member of the previous panel named as its start
    for i, s in enumerate(sig):
        last = i == nh - 1; choices = opts if last else P[i]; shown = [st.show(kinds[i + 1], o) for o in choices]
        for src in ([c["start"]] if i == 0 else P[i - 1]):
            truth = (c["bridges"][0] if i == 0 else c["alts"][i - 1][src])       # the clear winner when the step starts from src (None if not clear)
            if i == 0: truth = c["bridges"][0]
            stem = f"{st.use(kinds)}. One finding in {st.COHORT}." + st.TAIL + "\n\n" + st.SEL[s].format(X=st.named(kinds[i], src), L="the options below") + " Which option is it?"
            out.append(dict(base, id=f"mh|hop|{cid}|{i}|{src}", task=f"{st.name}/{nh}hop/hop{i + 1}", mode="letter", labels=list(LET[:len(choices)]), user=mc(stem, shown),
                            gold=(choices.index(truth) if truth in choices else -1), meta=dict(meta, form="hop", hop=i, src=src, choices=choices, on_path=(src == ([c["start"]] + c["bridges"])[i]))))
    if kinds[-1] in st.PL:
        fmt = "\n\nReply with exactly these lines and nothing else:\n" + "".join(f"Step {i + 1}: <one name from the list of step {i + 1}>\n" for i in range(nh - 1)) + "Answer: <one name>"
        out.append(dict(base, id=f"mh|open|{cid}", task=f"{st.name}/{nh}hop/open", mode="gen", labels=None, user=chain_text(st, c, open_form=True) + fmt, gold=None, scorer="mh_open", max_new=48,
                        meta=dict(meta, form="open", universe=c["universe"])))
    return out

if __name__ == "__main__":
    info = {}; EVAL = []; TRAIN = []
    for st, banks in ((UKB(), ("held", "train")), (FIN(), ("fin",))):
        for bank in banks:
            for nh in (2, 3):
                cs, stat = chains(st, bank, nh); its = [x for n, c in enumerate(cs) for x in items_of(st, bank, c, n)]
                (TRAIN if bank == "train" else EVAL).extend(its)
                info[f"{st.name}|{bank}|{nh}"] = dict(chains=len(cs), starts=len({c["start"] for c in cs}), by_type={k: v for k, v in sorted(stat.items()) if v and ">" in k}, balance=stat["before balance: typical / not typical"],
                                                       by_form=dict(collections.Counter(x["meta"]["form"] for x in its)), by_use=dict(collections.Counter(x["meta"]["use"] for x in its if x["meta"]["form"] == "chain")),
                                                       gold_letter=dict(collections.Counter(LET[x["gold"]] for x in its if x["meta"]["form"] == "chain")))
                print(f"{st.name} {bank} {nh}-hop: {len(cs)} chains from {info[f'{st.name}|{bank}|{nh}']['starts']} starts, {len(info[f'{st.name}|{bank}|{nh}']['by_type'])} types, items {info[f'{st.name}|{bank}|{nh}']['by_form']}", flush=True)
    seen = set(); E2 = []
    for x in EVAL:              # the same single step can belong to several chains: keep every id (ids differ by chain) but the scorer pools by content
        assert x["id"] not in seen, x["id"]; seen.add(x["id"]); E2.append(x)
    json.dump(E2, open(HERE + "suite_mh.json", "w")); json.dump(TRAIN, open(HERE + "suite_mh_train.json", "w")); json.dump(info, open(HERE + "out/bank_info.json", "w"), indent=1)
    print("evaluation items", len(E2), dict(collections.Counter(x["task"] for x in E2))); print("training-bank items", len(TRAIN))
