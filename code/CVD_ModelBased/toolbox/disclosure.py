"""Disclosure gate of the RWE toolbox (2026-11-19) — the ONE place that decides what may leave the data zone.

Why it exists. An agent must never be the one that decides whether a number is safe: once the agent has read a number, the number has left. So the rules below are code, they run inside the
tool process BEFORE anything is serialised, and they fail closed: a value that no rule has explicitly released does not leave.

What every tool result goes through (in this order)
 1 request check     arguments are plain JSON; no identifier or date columns; no internal parameters; numbers have at most 4 significant digits; no path characters.
 2 closed language   every population is an expression in a small language (variable <op> number, joined by & | ~; x.isna() / x.notna()): no other calls, no arithmetic, no strings, no code. Only baseline
                     variables can be named (never identifiers, dates, times to event, ancestry components). '==' only on categorical variables; thresholds on continuous variables have
                     at most 3 significant digits.
 3 typed release     a tool cannot return a bare number. It must say what the number is: Cn (count of people), Pc (percentage), St (statistic computed on n people, optionally with the
                     events and the cells behind it), Qt (quantile), Ci (cumulative incidence), Rt (rate), Lb (a label that does not come from the data). Each constructor applies the rule
                     for its kind and returns None when the rule fails:
                       - a count is 0 or >= MIN_N, and is rounded to a multiple of ROUND (ROUND >= MIN_N), so the difference of any two released counts is never between 1 and MIN_N-1;
                       - a percentage needs n >= MIN_N and a numerator and a complement that are 0 or >= MIN_N; it is computed from the rounded numerator;
                       - a statistic needs n >= MIN_N people; events behind it must be 0 or >= MIN_N; every cell of a contrast must hold >= MIN_N people;
                       - a quantile needs >= MIN_N people on each side of it;
                       - a cumulative incidence moves in steps worth ROUND people.
 4 differencing rule every group on which statistics are released is registered (a 256-bucket sketch of who is in it, no identifiers). A later group that differs from a registered one
                     by 1..MIN_N-1 people is refused when it was reached (a) by a DIFFERENT population expression, in any tool, or (b) by the same tool with different numeric settings
                     (a window, a landmark, a time point): subtracting the two results would describe that small group. The same expression sent to another tool or for another outcome is
                     not compared (the tool's own exclusions, such as people who already have the outcome, are not something a caller can aim at one person).
 5 exit filter       the result is walked leaf by leaf: released values are unwrapped, text must be fixed text of the tool code, a known name, or the caller's own words; anything else is
                     dropped. Exceptions are reduced to a fixed sentence (the full text goes to the audit log, which stays in the data zone).
 6 audit log         one line per call in <data dir>/gate/: arguments, what was released / suppressed / withheld / refused, policy and a hash of the tool code.

Policy is read once at import from the environment of the operator (TB_MIN_N, TB_COUNT_ROUND, TB_ZERO_OK, TB_DIFF); nothing in a tool call can change it.
What this does NOT prove: that no combination of many answers can ever isolate a person. Rules 1-5 make each released value satisfy the custodian's
minimum-count rule and block the simple subtraction attacks; a formal guarantee against arbitrary combinations needs added noise (differential privacy) or a human output check."""
import os, ast, io, re, json, time, math, hashlib, inspect, threading, tokenize, fcntl
import numpy as np, pandas as pd

MIN_N = int(os.environ.get("TB_MIN_N", 10))                      # smallest group that may be described: 10 on UK Biobank, 21 on All of Us (counts of 1-20 may not leave the Workbench)
_b = os.environ.get("TB_COUNT_ROUND"); ROUND = max(1, int(_b)) if _b else 5 * math.ceil(MIN_N / 5)   # counts are multiples of this (10 / 25); TB_COUNT_ROUND=1 = exact counts (only to reproduce files made before the gate)
ZERO_OK = os.environ.get("TB_ZERO_OK", "1") != "0"               # a count of 0 may be shown (All of Us allows it)
DIFF = os.environ.get("TB_DIFF", "1") != "0"                     # differencing rule on
STRICT = os.environ.get("TB_GATE_STRICT") == "1"                 # development only: an unreleased value reaching the exit raises instead of being dropped
MAX_SIG, MAX_SIG_ARG, MAX_ATOMS, MAX_ITEMS, MAX_STR, NB = 3, 4, 16, 60, 600, 256
PRIVATE = {"max_n", "max_people", "seed", "return_labels", "pcs"}   # parameters of the tool code that a caller may not set (sub-sampling and labels could be used to single people out)
POLICY = dict(min_n=MIN_N, count_round=ROUND, zero_ok=ZERO_OK, differencing_rule=DIFF, threshold_digits=MAX_SIG, max_conditions=MAX_ATOMS)
_tl = threading.local(); _lock = threading.Lock()
class Refused(Exception): """the request is not allowed; the message is fixed text plus the caller's own words, so it may be shown."""
class GateError(Exception): pass
def _tally(k, v=1):
    c = getattr(_tl, "ctx", None)
    if c is not None: c[k] = c.get(k, 0) + v

# ------------------------------------------------------------------ 3. typed release
class RInt(int): pass
class RFloat(float): pass
class RStr(str): pass
def _small(k): return 0 < int(k) < MIN_N
def rc(k):
    """a count as it may be used inside a released quantity: rounded to a multiple of ROUND (never below ROUND for a non-zero count)."""
    k = int(k); return k if ROUND <= 1 or k == 0 else max(ROUND, ROUND * int(math.floor(k / ROUND + 0.5)))
def Cn(k):
    """a number of people (or of events, one per person)."""
    k = int(k)
    if _small(k) or (k == 0 and not ZERO_OK): _tally("suppressed"); return None
    return RInt(rc(k))
def Pc(k, n, d=2):
    """percentage k / n. Numerator and complement must be 0 or >= MIN_N; the value is computed from the rounded numerator."""
    k, n = int(k), int(n)
    if n < MIN_N or _small(k) or _small(n - k) or (not ZERO_OK and k in (0, n)): _tally("suppressed"); return None
    return RFloat(round(min(100.0, 100.0 * (k if k in (0, n) else rc(k)) / n), d))
def St(x, n, k=3, ev=None, parts=None, sig=None):
    """a statistic computed from n people. ev = events behind it (0 or >= MIN_N); parts = sizes of the cells it contrasts (each >= MIN_N); sig = significant digits instead of k decimals."""
    try: x = float(x)
    except (TypeError, ValueError): return None
    if not math.isfinite(x): return None
    if int(n) < MIN_N or (ev is not None and (_small(ev) or (int(ev) == 0 and not ZERO_OK))) or (parts is not None and any(int(p) < MIN_N for p in parts)): _tally("suppressed"); return None
    return RFloat(float(f"{x:.{sig - 1}e}") if sig else round(x, k))
def Qt(x, q, n, k=3):
    """a quantile: at least MIN_N people must lie on each side of it."""
    if int(int(n) * min(q, 1 - q)) < MIN_N: _tally("suppressed"); return None
    return St(x, n, k)
def Ci(p, n, ev, d=2):
    """cumulative incidence (p = proportion 0-1) among n people with ev events so far, as a percentage that moves in steps worth ROUND people."""
    try: p = float(p)
    except (TypeError, ValueError): return None
    if not math.isfinite(p) or int(n) < MIN_N or _small(ev) or (int(ev) == 0 and not ZERO_OK): _tally("suppressed"); return None
    if ROUND > 1: u = ROUND / int(n); p = min(1.0, max(0.0, round(p / u) * u))
    return RFloat(round(100.0 * p, d))
def Rt(ev, py, n, per=1000.0, d=2):
    """events per `per` person-years, computed from the rounded number of events."""
    if int(n) < MIN_N or _small(ev) or py <= 0 or (int(ev) == 0 and not ZERO_OK): _tally("suppressed"); return None
    return RFloat(round(per * rc(ev) / float(py), d))
def Lb(x):
    """a label: a value that comes from the request or from fixed code, never from the data (a bin edge, a time point, a name)."""
    if x is None or isinstance(x, (bool, RInt, RFloat, RStr)): return x
    if isinstance(x, (int, np.integer)): return RInt(int(x))
    if isinstance(x, (float, np.floating)): return RFloat(float(x)) if math.isfinite(float(x)) else None
    if isinstance(x, str): return RStr(x)
    if isinstance(x, (list, tuple)): return [Lb(v) for v in x]
    if isinstance(x, dict): return {Lb(k): Lb(v) for k, v in x.items()}
    raise GateError("a label must be a number, a text or a list of them")

# ------------------------------------------------------------------ 2. closed expression language
DENY = re.compile(r"^(eid|person_id|research_id|birth_day|day_0|fu|idx|idx_a|idx_b|last|scripts|first_rx_day|last_rx_day|pc\d+|[TtE]_.*|L\d+_[TE]_.*)$")
IDWORD = re.compile(r"\b(eid|person_id|research_id|birth_day|day_0)\b")
_S = dict(person=None, dir=None, kind={}, parsed={}, files=[]); VOCAB = set(); LITERALS = set()
OPS = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal, ast.Eq: np.equal, ast.NotEq: np.not_equal}
GRAMMAR = "a population is written as conditions `variable <op> number` (op: < <= > >= == !=) joined by & | ~ and parentheses, e.g. (dm==1) & (bmi>=30); `x.notna()` / `x.isna()` test whether a value is recorded"
def var(name, need=None):
    """check that a variable may be named by a caller; returns 'discrete' or 'continuous'."""
    P = _S["person"]() if _S["person"] else None
    if not isinstance(name, str) or DENY.match(name) or P is None or name not in P.columns: raise Refused(f"unknown or protected variable: {str(name)[:40]}")
    if name not in _S["kind"]:
        x = pd.to_numeric(P[name], errors="coerce").values.astype(float); x = x[np.isfinite(x)]
        _S["kind"][name] = "discrete" if len(x) == 0 or (np.all(x == np.round(x)) and len(np.unique(x)) <= 100) else "continuous"
    if need and _S["kind"][name] != need: raise Refused(f"'==', '!=' and 'in' are only allowed on categorical variables; write a range for {name}")
    return _S["kind"][name]
def _num(node):
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)) and not isinstance(node.operand.value, bool):
        return -float(node.operand.value) if isinstance(node.op, ast.USub) else float(node.operand.value)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)): return float(node.value)
    return None
def _sig_ok(v, k=MAX_SIG): return v == 0 or float(f"{v:.{k - 1}e}") == v
def _check(node, st):
    if isinstance(node, ast.BoolOp):
        for v in node.values: _check(v, st)
        return
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not): return _check(node.operand, st)
    if isinstance(node, ast.Name): var(node.id, "discrete"); st[0] += 1; return        # a bare 0/1 variable means variable == 1
    if isinstance(node, ast.Compare):
        terms = [node.left] + list(node.comparators); st[0] += len(node.ops)
        for a, op, b in zip(terms[:-1], node.ops, terms[1:]):
            if isinstance(op, (ast.In, ast.NotIn)):
                if not isinstance(a, ast.Name) or not isinstance(b, (ast.List, ast.Tuple)) or any(_num(e) is None for e in b.elts): raise Refused("'in' needs a variable and a list of numbers. " + GRAMMAR)
                var(a.id, "discrete"); continue
            na, nb = isinstance(a, ast.Name), isinstance(b, ast.Name)
            if na and nb and a.id == b.id and isinstance(op, (ast.Eq, ast.NotEq)): var(a.id); continue      # x == x : the value is recorded; x != x : it is missing
            if type(op) not in OPS or na == nb: raise Refused("each condition must compare one variable with one number. " + GRAMMAR)
            name, c = (a.id, _num(b)) if na else (b.id, _num(a))
            if c is None: raise Refused("each condition must compare one variable with one number. " + GRAMMAR)
            kind = var(name, "discrete" if isinstance(op, (ast.Eq, ast.NotEq)) else None)
            if kind == "continuous" and not _sig_ok(c): raise Refused(f"a threshold on a continuous variable may have at most {MAX_SIG} significant digits")
        return
    raise Refused("expression not allowed. " + GRAMMAR)
def _parse(expr):
    """validated syntax tree and canonical text of a population expression ('all' for everyone)."""
    if expr is None: return None, "all"
    if not isinstance(expr, str): raise Refused("a population must be written as text. " + GRAMMAR)
    s = expr.strip()
    if s in ("", "all"): return None, "all"
    if s in _S["parsed"]: return _S["parsed"][s]
    if len(s) > MAX_STR: raise Refused("expression too long")
    try:
        toks = []
        s2 = re.sub(r"\b([A-Za-z_]\w*)\.(isna|isnull)\(\)", r"(\1 != \1)", re.sub(r"\b([A-Za-z_]\w*)\.(notna|notnull)\(\)", r"(\1 == \1)", s))     # the two usual ways of asking whether a value is recorded
        for t in tokenize.generate_tokens(io.StringIO(s2.replace("&&", "&").replace("||", "|")).readline):
            if t.type in (tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER, tokenize.INDENT, tokenize.DEDENT): continue
            if t.type == tokenize.STRING or t.type == tokenize.ERRORTOKEN or t.string in ("@", "`", ".", "=", ":=", "**", "lambda"): raise Refused("expression not allowed. " + GRAMMAR)
            toks.append({"&": "and", "|": "or", "~": "not"}.get(t.string, t.string))      # the precedence of a data-frame query: & and | bind more loosely than comparisons
        tree = ast.parse(" ".join(toks), mode="eval")
    except Refused: raise
    except Exception: raise Refused("expression could not be read. " + GRAMMAR)
    st = [0]; _check(tree.body, st)
    if st[0] > MAX_ATOMS: raise Refused(f"an expression may hold at most {MAX_ATOMS} conditions")
    _S["parsed"][s] = (tree.body, ast.unparse(tree.body)); return _S["parsed"][s]
def _col(d, name):
    if name not in d.columns: raise Refused(f"variable not available for this tool: {name}")
    return pd.to_numeric(d[name], errors="coerce").values.astype(float)
def _eval(node, d):
    if isinstance(node, ast.BoolOp):
        m = _eval(node.values[0], d)
        for v in node.values[1:]: m = (m & _eval(v, d)) if isinstance(node.op, ast.And) else (m | _eval(v, d))
        return m
    if isinstance(node, ast.UnaryOp): return ~_eval(node.operand, d)
    if isinstance(node, ast.Name): return _col(d, node.id) == 1
    terms = [node.left] + list(node.comparators); m = np.ones(len(d), bool)
    for a, op, b in zip(terms[:-1], node.ops, terms[1:]):
        if isinstance(op, (ast.In, ast.NotIn)): r = np.isin(_col(d, a.id), [_num(e) for e in b.elts]); m &= r if isinstance(op, ast.In) else ~r; continue
        x = _col(d, a.id) if isinstance(a, ast.Name) else _num(a); y = _col(d, b.id) if isinstance(b, ast.Name) else _num(b)
        with np.errstate(invalid="ignore"): m &= OPS[type(op)](x, y)
    return m
def mask(d, expr):
    """boolean array over the rows of frame d for a population expression (missing values never satisfy a comparison other than '!=')."""
    tree, _ = _parse(expr); return np.ones(len(d), bool) if tree is None else _eval(tree, d)
def value(d, expr):
    """numeric array for an expression used as an exposure or mediator: a single variable name gives its values, a condition gives 0/1."""
    if isinstance(expr, str) and re.fullmatch(r"[A-Za-z_]\w*", expr.strip()) and expr.strip() != "all": var(expr.strip()); return _col(d, expr.strip())
    return mask(d, expr).astype(float)
def canon(expr): return _parse(expr)[1]

# ------------------------------------------------------------------ 4. differencing rule
REC = np.dtype([("ek", "u8"), ("tk", "u8"), ("nk", "u8"), ("n", "u4"), ("hs", "u8"), ("hx", "u8"), ("sk", "u2", (NB,))])     # ek: the expressions, tk: the tool, nk: its numeric settings
def _mix(x, salt):
    with np.errstate(over="ignore"):
        z = (x + np.uint64(salt)) * np.uint64(0x9E3779B97F4A7C15); z ^= z >> np.uint64(30); z *= np.uint64(0xBF58476D1CE4E5B9); z ^= z >> np.uint64(27); z *= np.uint64(0x94D049BB133111EB); z ^= z >> np.uint64(31)
    return z
class Ledger:
    """every group on which statistics were released: its size, a fingerprint and a bucket sketch of its members, and a hash of the expressions that defined it. No identifiers are stored."""
    def __init__(self, path=None):
        self.path = path; self.rows = np.zeros(0, REC); self.by_n = {}; self.seen = set(); self.read = 0; self.salt = [11, 22, 33]
        if path:
            sf = os.path.join(os.path.dirname(path), "salt")
            try: fd = os.open(sf, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600); os.write(fd, os.urandom(24)); os.close(fd)     # created once, atomically: processes that start together must agree on it
            except FileExistsError: pass
            for _ in range(50):
                raw = open(sf, "rb").read()
                if len(raw) >= 24: break
                time.sleep(0.1)
            self.salt = [int(x) for x in np.frombuffer(raw[:24], dtype="<u8")]; self.refresh()
    def refresh(self):
        """read records that this or another process appended since the last look."""
        if not self.path or not os.path.exists(self.path): return
        size = os.path.getsize(self.path) // REC.itemsize * REC.itemsize
        if size > self.read:
            with open(self.path, "rb") as f: f.seek(self.read); new = np.frombuffer(f.read(size - self.read), dtype=REC)
            self.read = size; self._index(new)
    def _index(self, new):
        base = len(self.rows); self.rows = np.concatenate([self.rows, new])
        for i, r in enumerate(new):
            key = (int(r["ek"]), int(r["tk"]), int(r["nk"]), int(r["hs"]), int(r["hx"]))
            if key not in self.seen: self.seen.add(key); self.by_n.setdefault(int(r["n"]), []).append(base + i)
    def record(self, ids, ek, tk=0, nk=0):
        h = pd.util.hash_array(np.asarray(pd.unique(np.asarray(ids)))); a = np.zeros(1, REC); a["ek"][0] = ek; a["tk"][0] = tk; a["nk"][0] = nk; a["n"][0] = len(h)
        with np.errstate(over="ignore"): a["hs"][0] = _mix(h, self.salt[0]).sum(dtype=np.uint64); a["hx"][0] = np.bitwise_xor.reduce(_mix(h, self.salt[1])) if len(h) else 0
        a["sk"][0] = np.minimum(np.bincount((_mix(h, self.salt[2]) % np.uint64(NB)).astype(np.int64), minlength=NB), 65535); return a[0]
    def conflict(self, r, pending=()):
        """True if a registered group defined by other expressions differs from r by 1..MIN_N-1 people. The bucket sketch gives a lower bound of the difference, so the test never passes a pair that is too close."""
        n = int(r["n"]); cand = [self.rows[i] for k in range(n - MIN_N + 1, n + MIN_N) for i in self.by_n.get(k, ())] + [p for p in pending if abs(int(p["n"]) - n) < MIN_N]
        for o in cand:
            if (o["hs"] == r["hs"] and o["hx"] == r["hx"] and o["n"] == r["n"]) or (o["ek"] == r["ek"] and (o["tk"] != r["tk"] or o["nk"] == r["nk"])): continue     # the same people; or the same expression in another tool / with the same settings
            if int(np.abs(o["sk"].astype(np.int64) - r["sk"].astype(np.int64)).sum()) < MIN_N: return True
        return False
    def commit(self, recs):
        recs = [r for r in recs if (int(r["ek"]), int(r["tk"]), int(r["nk"]), int(r["hs"]), int(r["hx"])) not in self.seen]
        if not recs: return
        new = np.array(recs, dtype=REC)
        with _lock:
            if self.path:
                with open(self.path, "ab") as f:
                    try: fcntl.lockf(f, fcntl.LOCK_EX)          # several processes may share one ledger; whole records only
                    except OSError: pass
                    f.write(new.tobytes()); f.flush()
                os.chmod(self.path, 0o600); self.refresh()      # re-read from the last known position: picks up these records and any that another process appended meanwhile
            else: self._index(new)
LEDGER = Ledger()
def reg(ids, *exprs):
    """declare the people a statistic is about to be released on; returns their number. Refuses the whole request if the group is too close to an earlier, differently defined one."""
    n = len(ids)
    if not DIFF or n < MIN_N: return n
    def text(e):
        try: return canon(e)
        except Refused: return str(e)          # a variable name used as an exposure: its own text is the key
    ek = int.from_bytes(hashlib.blake2b("|".join(sorted({text(e) for e in exprs if not (e is None or e == "")} or {"all"})).encode(), digest_size=8).digest(), "little")
    ctx = getattr(_tl, "ctx", None); r = LEDGER.record(ids, ek, *(ctx["sig"] if ctx else (0, 0))); LEDGER.refresh()
    if LEDGER.conflict(r, ctx["pending"] if ctx else ()):
        raise Refused(f"this group differs from the group of an earlier request by fewer than {MIN_N} people; the two results together would describe that small group, so the request is not answered")
    if ctx is not None: ctx["pending"].append(r)
    else: LEDGER.commit([r])
    return n

# ------------------------------------------------------------------ setup
def setup(data_dir, person, tag=""):
    """called once by the toolbox: where the audit log and the ledger live, and how to get the person table (the catalogue of variables a caller may name)."""
    global LEDGER
    _S["person"] = person; g = os.environ.get("TB_GATE_DIR") or os.path.join(data_dir, "gate")      # TB_GATE_DIR: another place for the log and the ledger (tests)
    try:
        os.makedirs(g, exist_ok=True); os.chmod(g, 0o700); _S["dir"] = g; LEDGER = Ledger(os.path.join(g, f"ledger2_min{MIN_N}{'_' + tag if tag else ''}.bin"))      # one ledger per regional fold: people of different folds never meet
    except Exception: _S["dir"] = None; LEDGER = Ledger()      # read-only data directory: the differencing rule still works inside this process, nothing is logged
def learn(path, names=()):
    """register a tool source file: its text constants are the only free text a result may carry, and it is part of the code hash written to the audit log."""
    src = open(path).read(); _S["files"].append((os.path.basename(path), hashlib.sha256(src.encode()).hexdigest()[:12]))
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Constant) and isinstance(n.value, str): LITERALS.add(n.value)
        if isinstance(n, ast.keyword) and n.arg: LITERALS.add(n.arg)          # dict(key=...) field names
    VOCAB.update(names)
def code_hash(): return hashlib.sha256(json.dumps(sorted(_S["files"])).encode()).hexdigest()[:12]
learn(os.path.abspath(__file__))

# ------------------------------------------------------------------ 1, 5, 6. the gate
def _check_args(x, depth=0):
    if x is None or isinstance(x, bool): return
    if isinstance(x, str):
        if len(x) > MAX_STR or IDWORD.search(x) or "/" in x or "\\" in x or ".." in x: raise Refused("text arguments may not name identifier or date columns, hold path characters, or be longer than 600 characters")
        return
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        if not math.isfinite(x) or (isinstance(x, float) and not _sig_ok(x, MAX_SIG_ARG)): raise Refused(f"numbers in a request may have at most {MAX_SIG_ARG} significant digits")
        return
    if depth > 6: raise Refused("arguments nested too deeply")
    if isinstance(x, (list, tuple)):
        if len(x) > MAX_ITEMS: raise Refused(f"a list may hold at most {MAX_ITEMS} items")
        for v in x: _check_args(v, depth + 1)
        return
    if isinstance(x, dict):
        if len(x) > MAX_ITEMS: raise Refused(f"a mapping may hold at most {MAX_ITEMS} entries")
        for k, v in x.items():
            if not isinstance(k, str): raise Refused("argument names must be text")
            _check_args(k, depth + 1); _check_args(v, depth + 1)
        return
    raise Refused("arguments must be plain JSON values")
def _plain(x):
    if isinstance(x, (list, tuple)): return [_plain(v) for v in x]
    if isinstance(x, dict): return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return float(x)
    return x
def _numbers(x, path=""):
    """every number in the arguments with its place: the numeric settings of a request."""
    if isinstance(x, bool) or x is None or isinstance(x, str): return []
    if isinstance(x, (int, float)): return [[path, x]]
    if isinstance(x, dict): return [p for k in sorted(x) for p in _numbers(x[k], f"{path}/{k}")]
    if isinstance(x, list): return [p for i, v in enumerate(x) for p in _numbers(v, f"{path}[{i}]")]
    return []
def _strings(x, out):
    if isinstance(x, str): out.add(x)
    elif isinstance(x, (list, tuple)): [_strings(v, out) for v in x]
    elif isinstance(x, dict): [(_strings(k, out), _strings(v, out)) for k, v in x.items()]
def _text_ok(s, ctx): return isinstance(s, RStr) or s in ctx["strings"] or s in LITERALS or s in VOCAB
def _clean(x, path, ctx):
    if x is None or isinstance(x, (bool, np.bool_)): return None if x is None else bool(x)
    if isinstance(x, RInt): ctx["released"] += 1; return int(x)
    if isinstance(x, RFloat): ctx["released"] += 1; return float(x)
    if isinstance(x, str):
        if _text_ok(x, ctx): return str(x)
        ctx["withheld"].append(path + " (text)"); return "[withheld]"
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if isinstance(k, RInt) or (isinstance(k, str) and _text_ok(k, ctx)): kk = int(k) if isinstance(k, RInt) else str(k)
            else: ctx["withheld"].append(path + "/<key>"); continue
            if isinstance(kk, str) and kk in ctx["bound"] and _plain(v) == ctx["bound"][kk] and not isinstance(v, (RInt, RFloat)): out[kk] = _plain(v); continue    # the caller's own argument, echoed under its own name
            out[kk] = _clean(v, f"{path}/{kk}", ctx)
        return out
    if isinstance(x, (list, tuple)): return [_clean(v, f"{path}[{i}]", ctx) for i, v in enumerate(x)]
    ctx["withheld"].append(f"{path} ({type(x).__name__})"); return None          # a bare number, an array, a table: nothing has released it
def _audit(rec):
    if not _S["dir"]: return
    try:
        f = os.path.join(_S["dir"], f"audit_{os.getpid()}.jsonl"); new = not os.path.exists(f)
        with _lock, open(f, "a") as h: h.write(json.dumps(rec, default=str) + "\n")
        if new: os.chmod(f, 0o600)
    except Exception: pass
def _explain(e, sig, ctx):
    """a fixed sentence for a failed tool; only names that the caller sent, or parameter names of the tool, are repeated."""
    if isinstance(e, TypeError) and "argument" in str(e): return "bad arguments; this tool accepts: " + ", ".join(p for p in sig.parameters if p not in PRIVATE)
    if isinstance(e, KeyError):
        k = str(e.args[0]) if e.args else ""; hit = next((s for s in ctx["strings"] if s and (k == s or k.endswith("_" + s) or k.endswith(":" + s))), None)
        return "unknown name" + (f": {hit}" if hit else "") + " (check variables, outcomes, diseases, drug classes and biomarker families against the data card)"
    return {"ValueError": "invalid value in the arguments", "ZeroDivisionError": "not estimable in this population", "LinAlgError": "the model could not be fitted in this population",
            "PerfectSeparationError": "the model could not be fitted in this population", "ConvergenceError": "the model did not converge"}.get(type(e).__name__, f"the tool could not compute this ({type(e).__name__})")
def gated(name, fn):
    """wrap a tool so that its result can only leave through the gate. A tool used inside another tool passes its values on still wrapped."""
    if getattr(fn, "_gated", False): return fn
    sig = inspect.signature(fn)
    def run(*a, **kw):
        if getattr(_tl, "ctx", None) is not None: return fn(*a, **kw)
        t0 = time.time(); ctx = dict(pending=[], released=0, withheld=[], strings=set(), bound={}, sig=(0, 0)); status = "ok"; detail = None
        try:
            if PRIVATE & set(kw): raise Refused("these parameters are fixed by the toolbox: " + ", ".join(sorted(PRIVATE & set(kw))))
            _check_args(list(a)); _check_args(kw)
            ba = sig.bind(*a, **kw); ba.apply_defaults(); ctx["bound"] = _plain(dict(ba.arguments)); _strings(ctx["bound"], ctx["strings"]); h8 = lambda t: int.from_bytes(hashlib.blake2b(t.encode(), digest_size=8).digest(), "little")
            ctx["sig"] = (h8(name), h8(json.dumps(_numbers(ctx["bound"]), sort_keys=True))); _tl.ctx = ctx
            raw = fn(*a, **kw); out = _clean(raw[0] if isinstance(raw, tuple) else raw, "", ctx)
            if ctx["withheld"] and STRICT: raise GateError(f"{name}: unreleased values reached the exit: {ctx['withheld'][:12]}")
            LEDGER.commit(ctx["pending"])
        except GateError: _tl.ctx = None; raise
        except Refused as e: status = "refused"; out = dict(tool=name, error="refused: " + str(e))
        except Exception as e:
            if STRICT and not isinstance(e, (KeyError, TypeError, ValueError)): _tl.ctx = None; raise
            status = "failed"; detail = repr(e)[:400]; out = dict(tool=name, error=_explain(e, sig, ctx))
        finally: _tl.ctx = None
        _audit(dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), tool=name, args=_plain(kw) if not a else [_plain(list(a)), _plain(kw)], status=status, released=ctx["released"], suppressed=ctx.get("suppressed", 0), withheld=ctx["withheld"][:20],
                    groups=len(ctx["pending"]), seconds=round(time.time() - t0, 2), detail=detail, policy=POLICY, code=code_hash())); return out
    run._gated = True; run.__name__ = name; run.__doc__ = fn.__doc__; run._raw = fn; return run
def install(ns, tools):
    """replace every tool in `tools` (and its name in the module namespace ns) by its gated version: after this there is no ungated public entry point."""
    for k, f in list(tools.items()): tools[k] = ns[k] = gated(k, f)
def call(tools, name, args):
    """the entry point for agents: a tool name and a JSON object of arguments."""
    if not isinstance(name, str) or name not in tools: return dict(tool=None, error="unknown tool; available: " + ", ".join(sorted(tools)))
    if not isinstance(args, dict): return dict(tool=name, error="arguments must be a JSON object")
    return tools[name](**args)
def status(): return dict(policy=POLICY, code=code_hash(), files=_S["files"], ledger_groups=len(LEDGER.seen), log_dir=_S["dir"])
