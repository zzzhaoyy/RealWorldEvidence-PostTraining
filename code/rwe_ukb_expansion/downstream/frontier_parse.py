#!/usr/bin/env python3
"""Strict parser of a frontier model's reply to a lettered question (audit S10, 2026-12-12).
The old rule took the first standalone A/B anywhere in the reply, so 'A or B? ...' counted as A and a letter inside the explanation ('the A allele') could
count as the answer. Rule now, on the stored reply (first 200 characters):
  1. the reply must LEAD with its answer: optional 'Answer:' / '(' / '**', then one letter among the allowed ones, then end, whitespace or . : , ) *
  2. a leading letter followed by 'or <letter>' / '/ <letter>' (a hedge such as 'A or B?') is AMBIGUOUS -> None
  3. a reply that reasons first and ENDS with its answer (last line is a bare letter or 'Answer: X'), stored in full (shorter than the storage cap: 200 characters until 2026-12-12, 2,000 since) -> that letter
  4. anything else -> None (the stored text is cut at 200 characters, a later answer cannot be recovered; such records are re-asked or count as wrong)
parse(reply, allowed='AB') -> letter or None;  status(reply, allowed) -> 'ok' / 'ambiguous' / 'no_leading_letter' / 'empty'"""
import re
def _lead(reply, allowed, cap=200):
    r = (reply or "").strip()
    if not r: return None, "empty"
    m = re.match(r"(?:\*\*|\(|answer\s*(?:is)?\s*:?\s*)*\(?([A-Z])\)?(?![A-Za-z])", r, re.I if False else 0) or re.match(r"(?i:answer\s*(?:is)?\s*:?\s*)\(?([A-Z])\)?(?![A-Za-z])", r)
    if not m or m.group(1) not in "ABC":
        last = r.splitlines()[-1].strip(); t = re.fullmatch(r"(?:\*\*)?(?i:(?:final\s+)?answer\s*(?:is)?\s*:?\s*)?\(?([ABC])\)?\.?(?:\*\*)?", last)
        if t and len((reply or '')) < cap: return (t.group(1), "ok_trailing") if t.group(1) in allowed else (None, "other_letter")
        return None, "no_leading_letter"
    rest = r[m.end():]
    if re.match(r"\s*(?:or|/|,)\s*\(?[ABC]\)?(?![A-Za-z])", rest): return None, "ambiguous"
    if m.group(1) not in allowed: return None, "other_letter"
    return m.group(1), "ok"
def parse(reply, allowed="AB", cap=200): return _lead(reply, allowed, cap)[0]
def status(reply, allowed="AB", cap=200): return _lead(reply, allowed, cap)[1]
import os, threading
_n = 0; _lk = threading.Lock()
def guard():
    """called before every NEW model call: stops the whole program once more than FRONTIER_MAX_NEW calls were started (default 0, so a cached run never calls)"""
    global _n
    with _lk:
        _n += 1
        if _n > int(os.environ.get("FRONTIER_MAX_NEW", "0")):
            print(f"frontier_parse.guard: new call number {_n} exceeds FRONTIER_MAX_NEW={os.environ.get('FRONTIER_MAX_NEW', '0')}; stopping", flush=True); os._exit(3)
if __name__ == "__main__":
    T = [("A", "A"), ("B.", "B"), ("A or B? COPD incidence", None), ("A or B: varicose", None), ("A. rs6511720 is an LDLR variant: the T allele lowers", "A"), ("B\n\nFTO rs9939609 A allele raises BMI", "B"),
         ("rs1333049 is the 9p21 variant. The A allele", None), ("(B)", "B"), ("Answer: A", "A"), ("**B**", "B"), ("C. COPD is only weakly", None), ("", None), ("A/B unclear", None), ("A, since B is", "A")]
    T += [("rs3798220 LPA OR ~1.5 for CAD; ABO ~1.1.\n\nA", "A"), ("Fibrates raise creatinine.\nAnswer: B", "B"), ("x" * 199 + "\nA", None), ("The A allele raises LDL", None)]
    for r, want in T: assert parse(r) == want, (r, parse(r), want)
    assert parse("C. no", "ABC") == "C"; print("parser self-test passed")
