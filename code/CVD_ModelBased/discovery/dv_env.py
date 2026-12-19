#!/usr/bin/env python3
"""Replication-verified discovery — the environment on the QUERYABLE region D.

A PROBLEM names one entity (a genotyped variant, a drug class, or a condition) and asks an open question. An executor model explores region D through the gated toolbox, then submits up to KMAX CLAIMS
written in the hypothesis language of dv_spec.py. This process never touches the held-out regions: dv_judge.py re-computes each claim there in separate processes and returns a verdict label only.

Fixed by the environment (a proposer can never change these): the problems, the claim language and design rules, the verdict rule, the data the executor may query (region D, aggregates only, through the disclosure gate),
the number of claims per problem. Changeable (the HARNESS): notes (playbook), tools_doc, skills_code (composite tools in restricted Python that can only call the base tools), params.
Splits are by entity cluster (a disease with the drug classes that treat it and the genes that define it), so nothing learned about one entity in training can be reused in validation or test."""
import os, sys, json, re, ast, time, random, threading, inspect, math, hashlib
import numpy as np, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); TBX = os.path.normpath(os.path.join(HERE, "..", "toolbox")); sys.path.insert(0, TBX); sys.path.insert(0, HERE); os.environ.setdefault("TB_FOLD", "D")
import toolbox2 as tb, toolbox as _t
assert _t.FOLD == "D", "the executor may only query region D"
import gq4_common as _g4, gq_common as _g0, gq3_llm as L
import dv_spec as S
sys.path.insert(0, "/path/to/cli_helpers"); import claude_clean as cc
OUT = HERE + "/out/"; RUNS = OUT + "runs/"; CACHE = OUT + "cacheD/"
for d in (OUT, RUNS, CACHE): os.makedirs(d, exist_ok=True); os.chmod(d, 0o700)
MODELNAME = {"opus": "Claude Opus 5.5", "q27": "Qwen3.8-27B", "q14": "Qwen3-14B"}; KMAX = 6
# ------------------------------------------------------------------ catalogue (names only, no data about people)
ENT = json.load(open(OUT + "entities_D.json"))
CARD = _g4.CARD4
VARIANTS = sorted(set(re.findall(r"rs\d+", CARD[CARD.index("Genotype columns g_<rsid>"):])))                      # the 22 variants documented in the data card
CAT = dict(columns=set(ENT["columns"]), outcomes=set(ENT["conditions"]) | set(tb.PERSON_OC), classes=set(ENT["drugs"]), variants=set(VARIANTS), biomarkers_pc={"hba1c", "glucose", "ldl", "hdl", "tc", "tg", "egfr", "sbp", "dbp", "weight", "bmi"})
# ------------------------------------------------------------------ problems
GENE = {m.group(2): m.group(1) for m in re.finditer(r"([A-Z0-9/]+(?: 1p13)?) (rs\d+)", CARD[CARD.index("Genotype columns g_<rsid>"):])}
GENE.update({"rs3798220": "LPA", "rs7412": "APOE", "rs1333049": "9p21 locus"})
COMPOSITE = {"bp", "raas", "glucose"}                                   # unions of other classes: usable in claims, not problems of their own
UNION = {"any_cancer"}                                                  # a union of other conditions: the same
MAJOR = ["chronic_kidney_disease", "dementia", "gout", "sleep_apnoea", "aortic_stenosis", "fatty_liver", "parkinsons_disease", "acute_kidney_injury", "peripheral_artery_disease", "ischaemic_stroke", "osteoporosis", "colorectal_cancer"]
def _problems():
    P = []
    for rs in VARIANTS:
        P.append(dict(pid="G_" + rs, kind="gene", entity=rs, vars=["g_" + rs], text=(
            f"TARGET VALIDATION. The genotyped variant {rs} ({GENE.get(rs, 'see the genotype list')}; counted allele and frequency in the genotype list) stands for a lifelong difference in the activity of its gene product. "
            "Find what the data show about it that a well-read scientist would NOT already expect: which conditions and biomarkers it is tied to and which of them more strongly, "
            "and in which groups of people (sex, age, diabetes, obesity, smoking, treatment, other genotypes) its effect is stronger, weaker or absent.")))
    for c, n in ENT["drugs"].items():
        if (n or 0) >= 500 and c not in COMPOSITE:
            P.append(dict(pid="R_" + c, kind="drug", entity=c, vars=[], text=(
                f"DRUG RESPONSE AND REPURPOSING. The drug class `{c}` (people who start it after baseline). Find what the data show about it that a well-read scientist would NOT already expect: "
                "which biomarkers change after it is started (intended and off-target), in which groups of people the change is larger or smaller, how it compares with other drug classes, "
                "and which outcomes follow it more or less often than after a comparator class.")))
    for c, n in ENT["conditions"].items():
        if ((n or 0) >= 800 or c in MAJOR) and c not in UNION:
            P.append(dict(pid="C_" + c, kind="cond", entity=c, vars=["h_" + c], text=(
                f"DISEASE MECHANISM. The condition `{c}` (history flag h_{c} = hospital record before baseline; as an outcome name it means a new diagnosis after baseline). "
                "Find what the data show about it that a well-read scientist would NOT already expect: which later conditions people with it are at higher or lower risk of and in whom that excess is stronger, "
                "how their biomarkers and biomarker trajectories differ, and which baseline factors or genotypes predict the condition itself, and in whom more strongly.")))
    return P
PROBLEMS = _problems(); PROB = {p["pid"]: p for p in PROBLEMS}
# entities that belong together and therefore go to the same split: the same gene; a gene and the drug class that acts on its product; genes of one pathway; drug classes that are each other's
# usual comparators in one indication; conditions whose definitions overlap or that are stages of one disease. A harness may not name any entity (check_harness), so it cannot carry a finding about one entity to another.
LINKS = [("G_rs429358", "G_rs7412"), ("G_rs10455872", "G_rs3798220"), ("G_rs11591147", "G_rs6511720", "G_rs12740374"), ("G_rs708272", "G_rs328", "G_rs662799"), ("G_rs2228145", "G_rs1205"), ("G_rs1800437", "G_rs10305492"), ("G_rs6025", "G_rs505922"),
         ("G_rs12916", "R_statin", "R_ezetimibe", "R_fibrate"), ("G_rs4343", "R_ace_inhibitor", "R_arb", "R_calcium_channel_blocker", "R_thiazide", "R_beta_blocker"),
         ("R_metformin", "R_sulfonylurea", "R_dpp4_inhibitor", "R_glitazone"), ("R_ssri", "R_tricyclic", "R_mirtazapine_snri"), ("R_nsaid", "R_opioid", "R_gabapentinoid"), ("R_aspirin", "R_clopidogrel", "R_warfarin"),
         ("R_loop_diuretic", "R_spironolactone"), ("R_allopurinol", "R_colchicine", "G_rs2231142"), ("R_inhaled_steroid", "R_tiotropium"), ("R_alpha_blocker", "R_finasteride"),
         ("C_depression", "C_mood_disorders"), ("C_ischaemic_heart_disease", "C_angina", "C_myocardial_infarction"), ("C_venous_thromboembolism", "C_pulmonary_embolism"), ("C_type2_diabetes", "C_type1_diabetes"),
         ("C_ischaemic_stroke", "C_tia"), ("C_chronic_kidney_disease", "C_acute_kidney_injury")]
def _clusters():
    par = {p: p for p in PROB}
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for g in LINKS:
        g = [x for x in g if x in PROB]
        for x in g[1:]: par[find(x)] = find(g[0])
    return {p: find(p) for p in PROB}
CLUSTER = _clusters()
TARGET = {"train": 0.40, "val": 0.30, "test": 0.30}
def _assign(seed):
    rnd = random.Random(seed); size = pd.Series(CLUSTER).value_counts(); tot = {s: 0 for s in TARGET}; out = {}
    for c in sorted(sorted(size.index), key=lambda c: (-size[c], rnd.random())):          # largest clusters first, each to the split furthest below its share
        s = min(TARGET, key=lambda s: (tot[s] + size[c]) / (TARGET[s] * len(PROB)) + rnd.random() * 0.05); out[c] = s; tot[s] += size[c]
    return out
def _imbalance(a):
    t = pd.crosstab(pd.Series({p: PROB[p]["kind"] for p in PROB}), pd.Series({p: a[CLUSTER[p]] for p in PROB}), normalize="index"); return float(sum(((t[k] - v) ** 2).sum() for k, v in TARGET.items()))
def splits():
    """cluster-disjoint train / validation / test; the seed is chosen only for balance of problem kind across splits (no outcome is looked at)."""
    f = OUT + "splits.json"
    if not os.path.exists(f):
        best = min(range(300), key=lambda sd: _imbalance(_assign(sd))); a = _assign(best); json.dump(dict(seed=best, cluster=a, pid={p: a[CLUSTER[p]] for p in PROB}), open(f, "w"), indent=0)
    return json.load(open(f))["pid"]
SPLIT = splits(); PIDS = {s: [p for p in PROB if SPLIT[p] == s] for s in TARGET}
# ------------------------------------------------------------------ extended test set (added 2026-11-25, after the loops had started: training, validation and the core test problems are untouched)
# Rule, fixed before any result on these problems existed: every condition not yet a problem with >= 300 hospital records before baseline or >= 1,000 new diagnoses after baseline in region D,
# and every drug class with 300-499 starters. An added entity that belongs with a training or validation cluster is left out; one that belongs with a test cluster joins it.
INC = json.load(open(OUT + "entities_D_incident.json")) if os.path.exists(OUT + "entities_D_incident.json") else {}
XLINKS = [("C_tia", "C_ischaemic_stroke"), ("C_pulmonary_embolism", "C_venous_thromboembolism"), ("C_heart_block_pacemaker", "C_conduction_disorder"), ("C_diabetic_eye_disease", "C_type2_diabetes"),
          ("C_substance_use_disorder", "C_tobacco_use_disorder", "C_alcohol_disorder"), ("C_cardiomyopathy", "C_heart_failure"), ("R_amiodarone", "R_digoxin")]
def _extended():
    core = {p["entity"] for p in PROBLEMS}; X = {}
    if not INC: return {}, {}
    for c, n in ENT["conditions"].items():
        if c not in core and c not in UNION and ((n or 0) >= 300 or (INC.get(c) or 0) >= 1000):
            X["C_" + c] = dict(pid="C_" + c, kind="cond", entity=c, vars=["h_" + c], text=PROB[next(p for p in PROB if p.startswith("C_"))]["text"].replace(next(p for p in PROB if p.startswith("C_"))[2:], c))
    for c, n in ENT["drugs"].items():
        if c not in core and c not in COMPOSITE and 300 <= (n or 0) < 500:
            X["R_" + c] = dict(pid="R_" + c, kind="drug", entity=c, vars=[], text=PROB[next(p for p in PROB if p.startswith("R_"))]["text"].replace(next(p for p in PROB if p.startswith("R_"))[2:], c))
    par = {x: x for x in X}
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    anchor = {}                                   # extra problem -> core clusters it is linked to
    for g in XLINKS:
        ex = [x for x in g if x in X]; co = {CLUSTER[x] for x in g if x in PROB}
        for x in ex[1:]: par[find(x)] = find(ex[0])
        for x in ex: anchor.setdefault(x, set()).update(co)
    comp = {}
    for x in X: comp.setdefault(find(x), set()).update(anchor.get(x, set()))
    keep, cl = {}, {}
    for x in X:
        co = comp[find(x)]
        if not co: keep[x] = X[x]; cl[x] = "X:" + find(x)
        elif len(co) == 1 and all(SPLIT[p] == "test" for p in PROB if CLUSTER[p] in co): keep[x] = X[x]; cl[x] = next(iter(co))
    return keep, cl
_XP, _XC = _extended(); PROB.update(_XP); CLUSTER.update(_XC); SPLIT.update({p: "test2" for p in _XP}); PIDS["test2"] = list(_XP); PIDS["test+test2"] = PIDS["test"] + PIDS["test2"]
# ------------------------------------------------------------------ fixed texts
SETTING = _g0.SETTING[:_g0.SETTING.index("The questions ask for patterns")].replace("SETTING (applies to every question). The questions concern", "SETTING. The data concern").strip()
AGENT = ("You are a scientist investigating one PROBLEM with real-world data. You can query ONE regional population (region D, about 170,000 people) through the toolbox below; every result is an aggregate.\n"
         f"When you have looked enough, you submit up to {KMAX} CLAIMS: formal hypotheses in the claim language below, each with your probabilities for its three possible conclusions.\n"
         "HOW CLAIMS ARE JUDGED. An independent judge re-computes every claim in TWO OTHER regions (about 330,000 people together) that nobody here can query, and applies a fixed rule:\n"
         " - a conclusion is established there only when it is large enough to matter AND statistically very clear (|z| >= 3.5, same direction in both regions); 'none' is established only when the regions are precise enough to rule a meaningful difference out;\n"
         " - your claim earns credit in proportion to the probability you gave to the conclusion that the held-out regions establish, and loses credit for probability placed on the others (a proper scoring rule: say what you believe);\n"
         " - the credit is counted RELATIVE to a knowledgeable model that sees the same claim but no data: a claim whose conclusion it would have predicted anyway earns almost nothing, a claim where the data move you in the right direction "
         "away from what it expects earns the most;\n"
         " - a claim that the held-out regions cannot decide (too few people or events, or the effect being compared is itself unclear) earns nothing, and so does a claim that breaks a design rule.\n"
         "So: look for patterns that are real (they will be re-tested in more people than you can see, so chance findings in small groups will fail), that are not textbook knowledge, and that the data can decide.")
TOOLS = (_g4.TOOLS4.replace("Outcome columns usable inside `where`: E_<outcome> (1 = event) and T_<outcome> (years from baseline) for mace, mace4, mi, stroke, hf, af, as, revasc, death, cvdeath, noncvdeath. Baseline history flags",
                            "Outcome names: mace, mi, stroke, hf, af, as, revasc, death, cvdeath, noncvdeath. Baseline history flags") +
         "\n test_claim(claim)                                          checks ONE claim against the design rules and computes its estimates in region D exactly as the judge will compute them elsewhere: returns valid / the rule broken, "
         "each estimate with its standard error, their difference with its standard error and z, and the conclusion region D alone supports. `p` may be left out here.")
assert "Outcome names: mace" in TOOLS
# ------------------------------------------------------------------ harness
BASE = dict(vid="h000", notes="", tools_doc=TOOLS, skills_code="", params=dict(rounds=5, cap=3000, budget=12000, max_calls=8))
PLIM = dict(rounds=(2, 6), cap=(1000, 6000), budget=(4000, 20000), max_calls=(1, 10)); MAXCODE = 14000; MAXNOTES = 6000; MAXDOC = 12000
DENY = {"open", "exec", "eval", "compile", "globals", "locals", "getattr", "setattr", "delattr", "vars", "input", "breakpoint", "exit", "quit", "help", "dir", "type", "object", "super", "memoryview", "bytearray", "bytes", "classmethod", "staticmethod", "property"}
GENERIC = {"statin", "glucose", "bp"}          # class names that are also names of baseline variables or biomarker families
ENTITY_WORDS = (set(ENT["drugs"]) | set(ENT["conditions"]) | {c[2:] for c in ENT["columns"] if c.startswith("g_")} | {g for v in GENE.values() for g in re.split(r"[/ ]", v) if len(g) >= 3 and not g.isdigit()}) - GENERIC
def entity_words(text): return sorted({w for w in re.findall(r"[A-Za-z][A-Za-z0-9_]+", text or "") if w in ENTITY_WORDS or w.lower() in ENTITY_WORDS})
def check_harness(h):
    """static check of a candidate harness; returns None or the reason it is refused."""
    bad = [w for w in entity_words((h.get("notes") or "") + "\n" + (h.get("skills_code") or "")) ] + [w for w in entity_words(h.get("tools_doc") or "") if w not in entity_words(TOOLS)]
    if bad: return f"the harness names specific entities ({', '.join(sorted(set(bad))[:12])}): notes, composite tools and tool documentation must stay general (no drug class, condition, gene or variant names), because validation and test are about other entities"
    if len(h.get("notes") or "") > MAXNOTES: return f"notes longer than {MAXNOTES} characters"
    if len(h.get("tools_doc") or "") > MAXDOC: return f"tools_doc longer than {MAXDOC} characters"
    for k, (lo, hi) in PLIM.items():
        v = (h.get("params") or {}).get(k)
        if not isinstance(v, int) or not lo <= v <= hi: return f"params.{k} must be an integer in [{lo}, {hi}]"
    src = h.get("skills_code") or ""
    if len(src) > MAXCODE: return f"skills_code longer than {MAXCODE} characters"
    try: tree = ast.parse(src)
    except SyntaxError as e: return f"skills_code syntax error: {e}"
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.Assign, ast.Expr)): return f"line {node.lineno}: only function definitions and constant assignments are allowed at top level"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.ClassDef, ast.AsyncFunctionDef, ast.With, ast.AsyncWith, ast.Await, ast.Yield, ast.YieldFrom, ast.While)): return f"line {node.lineno}: {type(node).__name__} is not allowed"
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"): return f"line {node.lineno}: attribute names starting with an underscore are not allowed"
        if isinstance(node, ast.Name) and (node.id in DENY or node.id.startswith("__")): return f"line {node.lineno}: name `{node.id}` is not allowed"
    return None
_tl = threading.local(); _CACHE = {}; MAXBASE = 40; _clock = threading.Lock()
def _disk(k): return CACHE + hashlib.blake2b(k.encode(), digest_size=12).hexdigest() + ".json"
def raw_call(tool, args):
    """one gated data query on region D; results are cached in memory and on disk (the tools are deterministic, and what is cached already passed the gate)."""
    try: k = tool + "|" + json.dumps(args, sort_keys=True)
    except Exception: return dict(tool=tool, error="arguments are not JSON-serialisable")
    if k in _CACHE: return _CACHE[k]
    f = _disk(k)
    if os.path.exists(f):
        try: _CACHE[k] = json.load(open(f)); return _CACHE[k]
        except Exception: pass
    try: r = json.loads(json.dumps(tb.call(tool, args if isinstance(args, dict) else {})))
    except Exception as e: r = dict(tool=tool, error="tool failed: " + type(e).__name__)
    _CACHE[k] = r
    tmp = f + f".{os.getpid()}.{threading.get_ident()}.tmp"
    try: json.dump(r, open(tmp, "w")); os.chmod(tmp, 0o600); os.replace(tmp, f)
    except Exception: pass
    return r
def base_call(tool, args):
    st = getattr(_tl, "st", None)
    if st is not None:
        st["base"] += 1
        if st.get("in_skill") and st["skill_base"] >= MAXBASE: return dict(tool=tool, error=f"a composite tool may make at most {MAXBASE} data queries")
        if st.get("in_skill"): st["skill_base"] += 1
    if tool == "test_claim": return test_claim((args or {}).get("claim") if isinstance(args, dict) else None)
    if tool not in tb.TOOLS: return dict(tool=tool, error="unknown tool")
    return json.loads(json.dumps(raw_call(tool, args)))          # a copy, so that a composite tool cannot alter the cached result
SAFE = {k: (__builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)) for k in ("abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "len", "list", "max", "min", "range", "round", "set", "sorted", "str", "sum", "tuple", "zip",
                                                                                               "isinstance", "map", "filter", "reversed", "Exception", "ValueError", "KeyError", "TypeError", "IndexError", "ZeroDivisionError")}
def load_skills(h):
    src = h.get("skills_code") or ""
    if not src.strip(): return {}
    ns = {"__builtins__": dict(SAFE), "call": base_call, "log": math.log, "exp": math.exp, "sqrt": math.sqrt, "isfinite": math.isfinite, "ncdf": S.ncdf, "dumps": json.dumps, "loads": json.loads}
    tree = ast.parse(src); exec(compile(tree, "<skills>", "exec"), ns)
    return {n.name: ns[n.name] for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_")}
def skills_doc(skills):
    if not skills: return ""
    return "\n\nCOMPOSITE TOOLS (called exactly like the tools above, with keyword arguments):\n" + "\n".join(f" {n}{inspect.signature(f)}\n     {(inspect.getdoc(f) or 'no description').strip()[:700]}" for n, f in skills.items())
def head(h, skills):
    P = h["params"]; notes = ("\n\nHOW TO WORK (playbook):\n" + h["notes"].strip()) if (h.get("notes") or "").strip() else ""
    return (AGENT + "\n\n" + SETTING + "\n\n" + CARD + "\n\n" + S.LANGUAGE + "\n\n" + h["tools_doc"] + skills_doc(skills) + notes +
            f"\n\nYou have at most {P['rounds']} rounds. Each round reply with ONE JSON object and nothing else: either " + '{"calls":[{"tool":"<tool name>","args":{...}}, ...]}' + f" (up to {P['max_calls']} calls; their results come back in the next round) or " +
            '{"claims":[<claim>, ...]}' + f" (up to {KMAX} claims; this ends the problem; an empty list is allowed when nothing is worth claiming). In the last round you must give claims. "
            "Keep every reply short (a list argument may hold at most 30 names): a reply that is cut off is lost. When a call returns an error, change the call instead of repeating it.")
HINT = " -> split the list: at most 30 names per call (several calls in one round are fine), or leave the list argument out to get the tool's default panel"
def dispatch(name, args, skills):
    st = _tl.st
    try: key = str(name) + "|" + json.dumps(args, sort_keys=True)
    except Exception: key = None
    if key is not None and key in st.setdefault("failed", {}): return dict(tool=name, error="NOT RUN: this exact call already failed in this problem (" + st["failed"][key][:120] + "). Change the call.")
    x = _dispatch(name, args, skills)
    if isinstance(x, dict) and x.get("error"):
        if "a list may hold at most" in str(x["error"]): x["error"] = str(x["error"]) + HINT
        if key is not None: st["failed"][key] = str(x["error"])
    return x
def _dispatch(name, args, skills):
    st = _tl.st
    if name in skills:
        st["in_skill"] = True; st["skill_base"] = 0
        try: x = skills[name](**(args if isinstance(args, dict) else {}))
        except Exception as e: x = dict(tool=name, error=repr(e)[:300])
        st["in_skill"] = False; return x
    return base_call(name, args if isinstance(args, dict) else {})
# ------------------------------------------------------------------ claims: design rules and computation on region D
LAB = {"effect": ("up", "down", "none"), "contrast": ("A", "B", "none")}
def evaluate(raw, prob=None, seen=None, need_p=True):
    """one claim -> dict(status 'ok' | 'void', reason, claim (normalised), family, est (per estimate: [value, se] or None), d, se, oracle (0/1/2), p). No held-out data are involved."""
    c = raw
    if not need_p and isinstance(raw, dict) and not isinstance(raw.get("p"), dict): c = dict(raw, p={k: 1 for k in LAB.get(raw.get("form"), ("A", "B", "none"))})
    try: c = S.norm_claim(c)
    except S.SpecError as e: return dict(status="void", reason=str(e), claim=None)
    out = dict(status="void", claim={k: v for k, v in c.items() if k != "p"}, p=c["p"], family=S.family(c)); bad = S.check_static(c, CAT)
    if bad: out["reason"] = bad; return out
    if prob is not None and not S.relevant(c, prob): out["reason"] = f"O7 the claim does not involve the entity of the problem ({prob['entity']})"; return out
    if seen is not None and out["family"] in seen: out["reason"] = "O6 the same hypothesis was already claimed in this problem"; return out
    if c["form"] == "contrast" and S.dims(c) == ["population"]:
        wa, wb = c["A"]["where"], c["B"]["where"]
        if wa == "all" or wb == "all": out["reason"] = "O3 the two populations overlap (one of them is everyone)"; return out
        r = raw_call("cohort", dict(where=f"({wa}) & ({wb})"))
        if r.get("error") or r.get("n"): out["reason"] = "O3 the two populations overlap; a contrast between populations needs two groups with no person in common"; return out
    est = [S.extract(e, raw_call(*S.call_of(e))) for e in S.ests(c)]; out["est"] = est
    if any(x is None for x in est):
        why = [(raw_call(*S.call_of(e)).get("error") or "the tool returned no estimate (too few people or events, or a suppressed cell)") for e, x in zip(S.ests(c), est) if x is None]
        out["reason"] = "O1 not estimable in region D: " + str(why[0])[:160]; return out
    o, d, s = S.oracle_D(c, est); out.update(d=d, se=s, oracle=o)
    top = int(np.argmax(c["p"]))
    if top in (0, 1) and o == 1 - top: out["reason"] = "T the conclusion you favour is contradicted by region D itself (the difference there points the other way and is statistically clear)"; return out
    if seen is not None: seen.add(out["family"])
    out["status"] = "ok"; return out
def test_claim(claim):
    r = evaluate(claim, need_p=False)
    if r.get("claim") is None: return dict(tool="test_claim", valid=False, rule_broken=r["reason"])
    lab = LAB[r["claim"]["form"]]; out = dict(tool="test_claim", valid=r["status"] == "ok" or str(r.get("reason", "")).startswith("T "), estimates=[None if x is None else dict(value=round(x[0], 4), se=round(x[1], 4)) for x in r.get("est", [])])
    if "d" in r: out.update(difference=round(r["d"], 4), se=round(r["se"], 4), z=round(r["d"] / r["se"], 2), region_D_supports=lab[r["oracle"]],
                            note="difference > 0 means '" + lab[0] + "'; scale: " + ("log ratio" if S.scale_of(r["claim"]) == "logratio" else "SD"))
    elif r.get("reason"): out["rule_broken"] = r["reason"]; out["valid"] = False
    return out
# ------------------------------------------------------------------ executor
def chat(model, prompt, temp=0.2, mx=1800, seed=0, timeout=900):
    """-> (text, prompt tokens, completion tokens)"""
    if model in L.PORT:
        if model not in L._ID: L._ID[model] = requests.get(f"http://localhost:{L.PORT[model]}/v1/models", timeout=10).json()["data"][0]["id"]
        for _ in range(3):
            try:
                r = requests.post(f"http://localhost:{L.PORT[model]}/v1/chat/completions", json=dict(model=L._ID[model], messages=[dict(role="user", content=prompt)], temperature=temp, max_tokens=mx, seed=seed, chat_template_kwargs=dict(enable_thinking=False)), timeout=timeout).json()
                return r["choices"][0]["message"]["content"] or "", r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"]
            except Exception: time.sleep(3)
        return "", 0, 0
    for k in range(5):
        try: o = cc.call(prompt, model, timeout=timeout)
        except Exception as e: o = {"text": "", "err": repr(e)[:300]}
        if o.get("text"): return o["text"], o.get("in_tok", 0), o.get("out_tok", 0)
        with open(RUNS + "claude_errors.log", "a") as f: f.write(time.strftime("%H:%M:%S ") + model + f" try {k} | " + str(o.get("err", ""))[:300].replace("\n", " ") + "\n")
        time.sleep(30 * (k + 1))
    return "", 0, 0
def _json(o):
    m = re.search(r"\{.*\}", o, re.S)
    try: j = json.loads(m.group(0)); assert isinstance(j, dict); return j
    except Exception: return None
def solve(h, skills, HEAD, pid, model, rep):
    """the executor works on one problem; returns its claims with their status in region D (no verdicts: those come from the judge)."""
    prob = PROB[pid]; P = h["params"]; _tl.st = dict(base=0, in_skill=False, skill_base=0); hist = ""; log = []; ti = to = ncall = 0; errs = []; claims = None
    for rd in range(P["rounds"]):
        last = rd == P["rounds"] - 1
        p = HEAD + "\n\nPROBLEM: " + prob["text"] + hist + f"\n\nThis is round {rd + 1} of {P['rounds']}." + (" You must give your claims now." if last else "")
        o, a, b = chat(model, p, seed=1000 * rep + rd); ti += a; to += b; j = _json(o)
        if j is None: hist += f"\n\nROUND {rd + 1}: your reply was not ONE valid JSON object (it may have been cut off: keep replies short)."; log.append(dict(round=rd, error="unparseable", raw=o[:300] + " ... " + o[-200:])); continue
        if "claims" in j and isinstance(j["claims"], list) and (ncall > 0 or last or not j["claims"]): claims = j["claims"]; break
        if "claims" in j: hist += f"\n\nROUND {rd + 1}: you gave claims without looking at the data; query it first."; log.append(dict(round=rd, error="claims without data")); continue
        calls = [c for c in (j.get("calls") or []) if isinstance(c, dict)][:P["max_calls"]]; cap = int(min(P["cap"], P["budget"] // max(1, len(calls)))); res = []
        for c in calls:
            x = dispatch(c.get("tool"), c.get("args") or {}, skills); s = json.dumps(x)[:cap]; e = (x.get("error") or x.get("rule_broken")) if isinstance(x, dict) else None; res.append((c, s, e)); ncall += 1
            if e: errs.append(str(e)[:120])
        log.append(dict(round=rd, calls=[dict(call=c, head=s[:420], error=e) for c, s, e in res])); hist += f"\n\nROUND {rd + 1} calls and results:\n" + "\n".join(json.dumps(c) + "\n-> " + s for c, s, e in res)
    explore = _tl.st["base"]; seen = set(); out = []
    for c in (claims or [])[:KMAX]: out.append(evaluate(c, prob, seen))
    log.append(dict(round=len(log), claims=len(out)))
    return dict(pid=pid, rep=rep, answered=claims is not None, claims=out, n_claims=len(out), n_ok=sum(x["status"] == "ok" for x in out), rounds=len(log), calls=ncall, base_calls=explore, tok_in=ti, tok_out=to, tokens=ti + to, errors=errs, log=log)
def run(h, pids, model="q27", reps=1, workers=8, label=""):
    """the executor works on each problem `reps` times with harness h; one row per (problem, repetition)."""
    skills = load_skills(h); HEAD = head(h, skills); jobs = [(p, r) for r in range(reps) for p in pids]; t0 = time.time(); out = []
    with ThreadPoolExecutor(workers) as ex:
        for i, x in enumerate(ex.map(lambda j: solve(h, skills, HEAD, j[0], model, j[1]), jobs)):
            out.append(x)
            if (i + 1) % 20 == 0: print(f"   {label} {i + 1}/{len(jobs)} claims/problem {np.mean([o['n_claims'] for o in out]):.2f} valid {np.mean([o['n_ok'] for o in out]):.2f} {time.time() - t0:.0f}s", flush=True)
    return out
def base_reference():
    """signature and docstring of every base tool, straight from the code (shown to the proposer only)."""
    return "\n".join(f" {n}{inspect.signature(f)}\n     {(inspect.getdoc(f) or '').strip()[:420]}" for n, f in sorted(tb.TOOLS.items()))
def save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True); json.dump(obj, open(path, "w"), indent=0); os.chmod(path, 0o600)
if __name__ == "__main__":
    print("core problems", len(PROBLEMS), pd.Series([p["kind"] for p in PROBLEMS]).value_counts().to_dict(), "| all problems", len(PROB), "| clusters", len(set(CLUSTER.values())))
    print(pd.crosstab(pd.Series({p: PROB[p]["kind"] for p in PROB}), pd.Series(SPLIT))); print("clusters per split", {s: len({CLUSTER[p] for p in PIDS[s]}) for s in PIDS})
    print("variants", len(VARIANTS), GENE); print("check base harness:", check_harness(BASE), "| head chars", len(head(BASE, {})), "| base reference chars", len(base_reference()))
