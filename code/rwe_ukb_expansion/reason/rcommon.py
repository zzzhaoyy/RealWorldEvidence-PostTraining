"""Shared pieces of the reason-then-answer experiment (the form of RL used by Med-RLVR, EHRMind, PertMind and the post-training study of Fesser et al. 2026:
the model writes a short reasoning passage and then the answer; only the final answer is rewarded). No data access."""
import re
B = "/path/to/workspace/rwe_ukb_expansion_20261130/"; HERE = B + "reason/"; M7 = "/path/to/scratch/models/Qwen2.5-7B-Instruct"
SYS_R = ("You are an expert in epidemiology, clinical pharmacology and human genetics. Answer from your own knowledge about what large population cohorts show; no data are available. "
         "First reason briefly (at most 100 words) about what is known that bears on the question, then finish with a last line of the form 'Answer: X', where X is the letter of the option you judge most likely.")
TAIL = "Answer (A, B or C):"
def to_reason(messages):
    """the closed-book letter prompt (system, user) -> the reason-then-answer prompt for the same question"""
    u = messages[1]["content"]; assert u.rstrip().endswith(TAIL), u[-60:]
    return [{"role": "system", "content": SYS_R}, {"role": "user", "content": u.rstrip()[:-len(TAIL)] + "Reason briefly, then give the answer."}]
ANS = re.compile(r"Answer\s*:\s*\(?\s*([ABC])\b")
def parse(text):
    """(letter index or None, number of words written before the answer line)"""
    m = list(ANS.finditer(text))
    if not m: return None, len(text.split())
    return "ABC".index(m[-1].group(1)), len(text[:m[-1].start()].split())
MIN_WORDS = 15
def reward_of(text, gold):
    """1 right, 0 wrong, -0.5 no answer line, -0.25 an answer with fewer than MIN_WORDS words of reasoning (so that the policy cannot collapse to the bare letter)"""
    p, n = parse(text)
    if p is None: return -0.5
    if n < MIN_WORDS: return -0.25
    return 1.0 if p == gold else 0.0
def swap_user(messages):
    u = messages[1]["content"]; head, rest = u.split("\nA. ", 1); la, rest = rest.split("\nB. ", 1); lb, rest = rest.split("\nC. ", 1)
    return [messages[0], {"role": "user", "content": head + "\nA. " + lb + "\nB. " + la + "\nC. " + rest}]
