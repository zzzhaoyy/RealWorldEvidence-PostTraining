"""Shared scoring of the graded-reward forms (numbers and three-of-ten lists). The same functions give the RL reward and the evaluation score. No data access."""
import re, math, json, os
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; M7 = "/path/to/scratch/models/Qwen2.5-7B-Instruct"
TOL = json.load(open(HERE + "tolerance.json")) if os.path.exists(HERE + "tolerance.json") else {}
NUM = re.compile(r"[-+−]?\d+(?:\.\d+)?|[-+−]?\.\d+")
def parse_num(text, scale):
    """the first number of the reply, on the scale of the gold (log for ratios); None if there is none or a ratio is not positive"""
    m = NUM.search(text.replace(",", "."))
    if not m: return None
    v = float(m.group(0).replace("−", "-"))
    if scale == "ratio": return math.log(v) if 0.01 <= v <= 100 else None
    return v if abs(v) <= 5 else None
def score_num(text, gold, fam, scale, se=0.0):
    """1 when exact, falling linearly to 0 at an error of TOL[fam] (twice the error of always answering the family median, so that the trivial answer scores about 0.5); None if unparsable"""
    p = parse_num(text, scale)
    return None if p is None else max(0.0, 1.0 - max(0.0, abs(p - gold) - se) / TOL[fam])      # se > 0 (RL on imprecise cells): an error within one standard error costs nothing
LET = "ABCDEFGHIJ"
def parse_list(text):
    """three distinct option letters, or None"""
    L = re.findall(r"\b([A-J])\b", text.upper()); out = []
    for x in L:
        if x not in out: out.append(x)
    return [LET.index(x) for x in out[:3]] if len(out) >= 3 and len(L) <= 4 else None
def score_list(text, gains, best):
    """summed true absolute effect of the three chosen targets / that of the best three; None if unparsable"""
    p = parse_list(text)
    return None if p is None else sum(gains[i] for i in p) / sum(gains[i] for i in best)
def reward(text, meta):
    s = score_num(text, meta["gold"], meta["fam"], meta["scale"], meta.get("se", 0.0)) if meta["form"] == "num" else score_list(text, meta["gains"], meta["best"])
    return -0.5 if s is None else float(s)
def meta_of(r, explicit=False):
    """reward payload of one RL question. explicit=True (audit 2026-12-12, T3): a number row must state its reward tolerance in 'reward_se'; a missing key is an error,
    never a silent zero. Without it the old files are read as before ('se' when present, else 0)."""
    if r["form"] != "num": return dict(form="list", gains=r["gains"], best=r["best"], fam=r["fam"])
    if explicit: assert "reward_se" in r and r["reward_se"] is not None and "se" not in r, r["id"]
    return dict(form="num", gold=r["gold"], fam=r["fam"], scale=r["scale"], se=r["reward_se"] if "reward_se" in r else r.get("se", 0.0))

# question templates (identical to g10_build.py)
SYS = "You are an expert in epidemiology, clinical pharmacology and human genetics. Answer from your own knowledge about what large population cohorts show; no data are available. Reply with ONLY what is asked for, nothing else."
NUMQ = {"C2D": lambda e, t: f"Disease course. Compare adults who already had condition {e} at baseline with adults who had not. What is the age- and sex-standardised rate ratio for a NEW diagnosis of {t} after baseline?\n\nAnswer with one number (for example 1.4):",
        "B2C": lambda e, t: f"Risk factors. Consider new diagnoses of condition {e} after baseline. What is the hazard ratio per 1 SD higher baseline value of the biomarker {t} (adjusted for age and sex)?\n\nAnswer with one number (for example 1.15):",
        "C2B": lambda e, t: f"Disease profile. Compare adults with a history of condition {e} with adults without it. What is the standardised mean difference in the measurement {t} (in SD units; positive = higher in those with the condition)? A name ending in _pslope6 is the yearly trend of that measurement in primary care.\n\nAnswer with one signed number (for example -0.15):",
        "R2B": lambda e, t: f"Drug response. Consider first-time starters of the drug class {e}. Relative to matched people who did not start it, by how much does the primary-care measurement {t} change after the first prescription (in SD units; positive = it rises)?\n\nAnswer with one signed number (for example -0.15):"}
