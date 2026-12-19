#!/usr/bin/env python3
"""KG bridge — shared pieces: the two question sets (same entity / two targets, and same target / two entities), the strict training set, and the knowledge-graph text that is put into the prompt. No data access.
kg modes:  none     no graph text (closed book)
           kg       facts of the entities named in the question
           shuffle  the same format, but the facts belong to ANOTHER entity of the same kind and are printed under the question's names (control: is the content of the graph used, or only the extra text?)"""
import os, json, hashlib, collections
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); RL = ROOT + "/out/rl/"; OUT = ROOT + "/out/kgx/"
T2 = json.load(open(RL + "table2.json")); GENE = json.load(open(RL + "gene.json")); ITEMS = json.load(open(OUT + "items.json")); PAIRS = json.load(open(OUT + "pairs.json"))
PRE = {"cond": "cond:", "gene": "var:", "drug": "drug:"}; DOMAIN = {"C2D": "disease", "C2B": "disease", "B2C": "disease", "G2B": "genetics", "G2D": "genetics", "G2C": "genetics", "R2B": "drug"}
SYS = {"none": "You are an expert in epidemiology, clinical pharmacology and human genetics. Answer from your own knowledge about what large population cohorts show; no data are available. Reply with ONLY the letter of the option you judge most likely.",
       "kg": "You are an expert in epidemiology, clinical pharmacology and human genetics. Answer what a large population cohort would show. No cohort data are available; a few facts from a public biomedical knowledge graph are given and may or may not be relevant. Reply with ONLY the letter of the option you judge most likely."}
def ekey(pid): x = T2[pid]; return PRE[x["kind"]] + x["entity"]
def tkey(fam, t): return ("bio:" if fam in ("G2B", "C2B", "B2C", "R2B") else "cond:" if fam in ("G2D", "C2D") else "var:") + t
def _is_eval_entity(t): return any((p + t) in T2 and T2[p + t]["split"] != "train" for p in ("C_", "G_", "R_"))
_Q = {}
def questions(kind, split=None, strict=True):
    """kind 'within' (one entity, two targets) or 'cross' (one target, two entities). With strict, training questions that name an evaluation entity as a target are dropped, so that no evaluation entity appears anywhere in training."""
    if kind not in _Q:
        Q = json.load(open(RL + ("judge_questions.json" if kind == "within" else "judge_questions_x.json")))
        for q in Q: q["form"] = kind
        _Q[kind] = Q
    out = [q for q in _Q[kind] if split is None or q["split"] == split]
    if strict and kind == "within": out = [q for q in out if q["split"] != "train" or not (_is_eval_entity(q["a"]) or _is_eval_entity(q["b"]))]
    return out
def train_set(fams=None, n_cross=5000):
    w = questions("within", "train"); x = questions("cross", "train")[:n_cross]; qs = w + x; return [q for q in qs if not fams or q["fam"] in fams]
def _short(s, n=42): return s if len(s) <= n else s[:n - 1] + "…"
def _donor(pid, fam, targets, salt):
    """another entity of the same kind that has all the needed pairs in the graph table (deterministic)."""
    c = sorted(p for p in T2 if p != pid and T2[p]["kind"] == T2[pid]["kind"] and all(f"{p}|{fam}|{t}" in PAIRS for t in targets))
    return c[int(hashlib.blake2b(f"{salt}|{pid}".encode(), digest_size=6).hexdigest(), 16) % len(c)] if c else None
def _card(key, shown):
    x = ITEMS.get(key)
    if not x or not x["nodes"]: return f"{shown}: no graph entry"
    if x["kind"] == "cond": return f"{shown}: top genes {', '.join(x['top_genes'][:5]) or 'none'}" + (f"; phenotypes {', '.join(_short(p, 30) for p in x['top_pheno'][:3])}" if x["top_pheno"] else "") + (f"; pathways {', '.join(_short(p) for p in x['top_pw'][:2])}" if x["top_pw"] else "")
    if x["kind"] == "var": return f"{shown}: gene {', '.join(x['node_names'])}" + (f"; pathways {', '.join(_short(p) for p in x['top_pw'][:2])}" if x["top_pw"] else "")
    if x["kind"] == "drug": return f"{shown}: main targets {', '.join(x['top_genes'][:5]) or 'none'}" + (f"; pathways {', '.join(_short(p) for p in x['top_pw'][:2])}" if x["top_pw"] else "")
    return f"{shown}: top genes {', '.join(x['top_genes'][:5])}"
def _line(pkey, na, nb):
    p = PAIRS.get(pkey)
    if not p or not p["f"]["mapped"]: return f"{na} ~ {nb}: no graph entry"
    F = p["facts"]; parts = []
    if "direct" in F: g, s, r, n, k = F["direct"]; parts.append(f"gene {g} is associated (score {s:.2f}, rank {r} of {n})" + (f", {k} target genes associated" if k > 1 else ""))
    elif "shared" not in F: parts.append("no gene-level association")
    if "shared" in F: n, gs = F["shared"]; parts.append(f"{n} shared genes ({', '.join(gs)})" if n else "no shared genes")
    if F.get("pheno", (0,))[0]: parts.append(f"{F['pheno'][0]} shared phenotypes")
    if F.get("links"): parts.append("; ".join(F["links"]))
    pw = F.get("pw", (0, [])); parts.append(f"pathway overlap {pw[0]:.2f}" + (f" ({_short(pw[1][0], 36)})" if pw[0] >= 0.1 and pw[1] else ""))
    return f"{na} ~ {nb}: " + "; ".join(parts)
def kg_text(q, mode="kg"):
    if mode == "none": return ""
    fam = q["fam"]; shown = lambda pid: q["options"][0] if pid == q["pid"] and q["form"] == "cross" else q["options"][1] if q["form"] == "cross" else T2[pid]["entity"]
    if q["form"] == "within":
        src = q["pid"] if mode == "kg" else _donor(q["pid"], fam, (q["a"], q["b"]), q["qid"]); nm = T2[q["pid"]]["entity"]
        if src is None: return "Knowledge-graph facts: none available."
        L = [_card(ekey(src), nm), _line(f"{src}|{fam}|{q['a']}", nm, q["options"][0]), _line(f"{src}|{fam}|{q['b']}", nm, q["options"][1])]
    else:
        L = []
        for pid, nm in ((q["pid"], q["options"][0]), (q["pid_b"], q["options"][1])):
            src = pid if mode == "kg" else _donor(pid, fam, (q["target"],), q["qid"])
            if src is None: L.append(f"{nm}: no graph entry"); continue
            L += [_card(ekey(src), nm), _line(f"{src}|{fam}|{q['target']}", nm, q["target"])]
    return "Knowledge-graph facts (public biomedical databases, not the cohort):\n" + "\n".join("- " + l for l in L)
def prompt(q, mode="none"):
    kt = kg_text(q, mode); return [{"role": "system", "content": SYS["none" if mode == "none" else "kg"]}, {"role": "user", "content": q["question"] + ("\n\n" + kt if kt else "") + "\n\nOptions:\n" + "\n".join(f"{'ABC'[i]}. {o}" for i, o in enumerate(q["options"])) + "\n\nAnswer (A, B or C):"}]
if __name__ == "__main__":
    for kind in ("within", "cross"):
        for s in ("train", "val", "test"): qs = questions(kind, s); print(kind, s, len(qs), "entities", len({q["pid"] for q in qs} | {q.get("pid_b", q["pid"]) for q in qs}), dict(collections.Counter(DOMAIN[q["fam"]] for q in qs)))
    print("within train before the strict rule:", len(questions("within", "train", strict=False))); tr = train_set(); print("training set", len(tr), dict(collections.Counter(q["form"] for q in tr)), dict(collections.Counter(DOMAIN[q["fam"]] for q in tr)))
    ev = {T2[p]["entity"] for p in T2 if T2[p]["split"] != "train"}; import re
    bad = sum(1 for q in tr if any(re.search(r"(?<![A-Za-z0-9_])" + re.escape(e) + r"(?![A-Za-z0-9_])", q["question"] + " " + " ".join(q["options"])) for e in ev)); print("training questions that mention an evaluation entity:", bad)
    for q in (questions("within", "test")[5], questions("cross", "test")[7], [q for q in questions("within", "test") if q["fam"] == "G2D"][0], [q for q in questions("within", "test") if q["fam"] == "R2B"][0]):
        for m in ("kg", "shuffle"): print("\n[" + m + "]", prompt(q, m)[1]["content"], "| gold", "ABC"[q["gold"]])
