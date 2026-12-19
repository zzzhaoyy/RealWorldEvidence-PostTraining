"""Shared pieces of the multi-fact MATCH experiment: the check-then-answer form, its parser and its rewards. No data access.
The model is asked to check every candidate against every finding and only then answer:
    A. <condition>: 1 yes, 2 no
    B. <condition>: 1 yes, 2 yes
    Answer: B
A cell is 'yes' when the finding holds for that candidate in the cohort. The gold table comes from the verified single-effect facts (k10_build.py)."""
import re, json, os
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; M7 = "/path/to/scratch/models/Qwen2.5-7B-Instruct"; LET = "ABCDEF"
SYS_K = ("You are an expert in epidemiology, clinical pharmacology and human genetics. Answer from your own knowledge about what large population cohorts show; no data are available. "
         "Work in two parts. First check every option against every numbered finding, one line per option in the form 'A. <name>: 1 yes, 2 no' (yes = the finding holds for that condition). "
         "Then finish with a last line 'Answer: X', the letter of the one option for which every finding holds.")
def to_check(messages):
    """the direct MATCH prompt (system, user) -> the check-then-answer prompt for the same question"""
    u = messages[1]["content"]; i = u.rindex("\n\nAnswer ("); return [{"role": "system", "content": SYS_K}, {"role": "user", "content": u[:i] + "\n\nCheck every option against every finding, then give the answer."}]
def gold_table(meta): return [[int(t == k[2]) for t, k in zip(row, meta["clues"])] for row in meta["truth"]]        # 1 = the finding holds for that candidate
def gold_text(meta, names):
    tb = gold_table(meta); return "\n".join(f"{LET[i]}. {names[i]}: " + ", ".join(f"{j + 1} {'yes' if v else 'no'}" for j, v in enumerate(row)) for i, row in enumerate(tb)) + f"\nAnswer: {LET[[i for i, r in enumerate(tb) if all(r)][0]]}"
ANS = re.compile(r"Answer\s*:\s*\(?\s*([A-F])\b"); ROW = re.compile(r"^\s*([A-F])\s*[.):]", re.M); CELL = re.compile(r"(\d)\s*[:=]?\s*(yes|no)\b", re.I)
def parse(text, m, c):
    """(answer index or None, table of 1 / 0 / None with m rows and c columns)"""
    a = list(ANS.finditer(text)); ans = LET.index(a[-1].group(1)) if a and LET.index(a[-1].group(1)) < m else None; body = text[:a[-1].start()] if a else text; tb = [[None] * c for _ in range(m)]
    rows = list(ROW.finditer(body))
    for n, r in enumerate(rows):
        i = LET.index(r.group(1)); seg = body[r.end():rows[n + 1].start() if n + 1 < len(rows) else len(body)]
        if i >= m: continue
        for j, v in CELL.findall(seg):
            if 1 <= int(j) <= c and tb[i][int(j) - 1] is None: tb[i][int(j) - 1] = int(v.lower() == "yes")
    return ans, tb
def scores(text, meta, gold):
    """dict: answer right (0/1 or None when no answer line), share of table cells stated, share of stated cells that agree with the cohort, whether the answer follows from the model's OWN table"""
    m, c = meta["m"], meta["c"]; ans, tb = parse(text, m, c); gt = gold_table(meta); st = [(tb[i][j], gt[i][j]) for i in range(m) for j in range(c) if tb[i][j] is not None]
    full = [i for i in range(m) if all(v == 1 for v in tb[i])]
    return dict(answer=None if ans is None else int(ans == gold), stated=len(st) / (m * c), cells=(sum(a == b for a, b in st) / len(st)) if st else None, consistent=None if ans is None else int(full == [ans]))
def reward(text, meta, gold, w_proc=0.5):
    """RL reward: -0.5 without an answer line or with less than half of the table; otherwise (answer right) + w_proc x (share of ALL cells that are stated and agree with the cohort)"""
    s = scores(text, meta, gold)
    if s["answer"] is None or s["stated"] < 0.5: return -0.5
    return float(s["answer"]) + w_proc * (s["cells"] or 0.0) * s["stated"]
