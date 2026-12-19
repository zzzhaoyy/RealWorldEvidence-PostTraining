"""RWE-Q engine: evaluate a JSON query node on a person-level frame and return an AGGREGATE (never rows).
Shared by UK Biobank (server) and All of Us (Workbench). MIN_N: cells below it are suppressed (UKB 10, All of Us 21).
Node grammar (all `where` are pandas-query strings over the frame's columns):
  {"op":"count","where":W}                                    number of people
  {"op":"prop","where":W,"of":E}                              % of people in W who satisfy E
  {"op":"cuminc","where":W,"outcome":O,"t":YEARS,"pre":P}     Kaplan-Meier cumulative incidence (%) of outcome O by t years; time/event columns {P}T_{O}, {P}E_{O}
  {"op":"mean"|"median","where":W,"var":V}
  {"op":"ratio"|"diff","a":NODE,"b":NODE}
  {"op":"argmax"|"argmin","groups":{label:W,...},"stat":NODE} label of the group with the largest/smallest stat; "{G}" inside stat's where is replaced by the group's W
  {"op":"then","pick":ARGNODE,"stat":NODE}                    evaluate stat in the group picked by ARGNODE ("{G}" replaced)
"""
import numpy as np, pandas as pd, json, copy
MIN_N = 10
MASK = None    # set by the toolbox to the closed expression language (disclosure.mask); None = plain data-frame query (stand-alone use)
VAR = None     # set by the toolbox: checks that a variable may be named
COUNT = lambda n: n   # set by the toolbox: rounding of released counts
QUANT = None   # set by the toolbox: cumulative incidence in steps worth the rounding unit of people
class Suppressed(Exception): pass
def _sub(df, w): return df if w in (None, "", "all") else (df[MASK(df, w)] if MASK else df.query(w))
def _km(t, e, at):
    t = np.asarray(t, float); e = np.asarray(e, int); ok = np.isfinite(t); t = np.sort(t[ok]) if False else t[ok]; e = e[ok]
    ts = np.sort(t); te = np.sort(t[(e == 1) & (t <= at)]); n = len(ts)
    if len(te) == 0: return 0.0
    risk = n - np.searchsorted(ts, te, side="left") - (np.arange(len(te)) - np.searchsorted(te, te, side="left"))   # ties among events handled one by one
    return float(1 - np.prod(1 - 1.0 / np.maximum(risk, 1)))
def _repl(node, w):
    n = copy.deepcopy(node)
    def rec(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if isinstance(v, str): x[k] = v.replace("{G}", "(" + w + ")")
                else: rec(v)
        elif isinstance(x, list):
            for v in x: rec(v)
    rec(n); return n
def ev(df, node, info=None):
    """returns float or str label; raises Suppressed for small cells. info (list) collects n / events of every leaf."""
    op = node["op"]
    if op in ("count", "prop", "cuminc", "mean", "median"):
        d = _sub(df, node.get("where")); n = len(d)
        if op == "count":
            if 0 < n < MIN_N: raise Suppressed(f"fewer than {MIN_N} people")
            n = COUNT(n)
            if info is not None: info.append(dict(op=op, n=n, value=float(n)))
            return float(n)
        if n < MIN_N: raise Suppressed(f"n<{MIN_N}")
        if op == "prop":
            k = int((MASK(d, node["of"]) if MASK else d.eval(node["of"])).sum())
            if 0 < k < MIN_N or 0 < n - k < MIN_N: raise Suppressed("small numerator")
            v = min(100.0, 100.0 * (k if k in (0, n) else COUNT(k)) / n)      # from the rounded numerator
            if info is not None: info.append(dict(op=op, n=n, events=k, value=v))
            return v
        if op == "cuminc":
            p = node.get("pre", ""); t = d[p + "T_" + node["outcome"]].values; e = d[p + "E_" + node["outcome"]].values; ok = np.isfinite(t)
            k = int(((e == 1) & ok & (t <= node["t"])).sum())
            if ok.sum() < MIN_N or k < MIN_N: raise Suppressed(f"events<{MIN_N}")
            v = 100.0 * _km(t, e, node["t"]); v = 100.0 * QUANT(v / 100.0, int(ok.sum())) if QUANT else v
            if info is not None: info.append(dict(op=op, n=int(ok.sum()), events=k, value=v))
            return v
        if VAR: VAR(node["var"])
        v = pd.to_numeric(d[node["var"]], errors="coerce").dropna()
        if len(v) < (2 * MIN_N if op == "median" else MIN_N): raise Suppressed("n")
        r = float(v.mean() if op == "mean" else v.median())
        if info is not None: info.append(dict(op=op, n=len(v), value=r))
        return r
    if op in ("ratio", "diff"):
        a = ev(df, node["a"], info); b = ev(df, node["b"], info); return a / b if op == "ratio" else a - b
    if op in ("argmax", "argmin"):
        vals = {}
        for g, w in node["groups"].items(): vals[g] = ev(df, _repl(node["stat"], w), info)
        return (max if op == "argmax" else min)(vals, key=vals.get)
    if op == "then":
        g = ev(df, node["pick"], info); return ev(df, _repl(node["stat"], node["pick"]["groups"][g]), info)
    raise ValueError(op)
def safe(df, node):
    info = []
    try: return ev(df, node, info), info, None
    except Suppressed as e: return None, info, "suppressed: " + str(e)
    except Exception as e:
        if type(e).__name__ == "Refused": raise
        return None, info, "error: " + type(e).__name__
def boot(df, node, B=200, seed=0):
    """bootstrap 2.5/97.5 percentiles for numeric nodes; for label nodes the share of resamples giving the same label."""
    rng = np.random.default_rng(seed); out = []; n = len(df)
    for _ in range(B):
        try: out.append(ev(df.iloc[rng.integers(0, n, n)], node))
        except Exception: pass
    return out
