"""q_prompts — shared question-context builder for q06/q07 (copied verbatim from q05_info_ablation.py so the running q05 file stays untouched).
masker(r) masks drug / biologic / supplement names, code names and their abbreviations; context(r, cond) returns the registration lines and arm labels."""
import os, re, glob, json, pandas as pd
P = "/path/to/cli_helpers/prospective_qwen"
CLI = sorted(glob.glob("/path/to/home/.vscode-server/extensions/anthropic.claude-code-*-linux-x64/resources/native-binary/claude"), key=lambda p: [int(x) for x in re.findall(r"code-(\d+)\.(\d+)\.(\d+)", p)[0]])[-1]
# clean calls: run outside any git repo (no project auto-memory / CLAUDE.md / git status), auto-memory and CLAUDE.md off, neutral system prompt instead of
# the Claude Code agent prompt, no settings / hooks / MCP / skills, tools off. Residual reminders the OAuth CLI always adds: cwd, model id, date, user email.
CLEAN_CWD = "/path/to/workspace/llm_clean_cwd"
ENV = dict(os.environ, CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", CLAUDE_CODE_DISABLE_AUTO_MEMORY="1", CLAUDE_CODE_DISABLE_CLAUDE_MDS="1")
FLAGS = ["--tools", "", "--system-prompt", "You are a helpful assistant.", "--setting-sources", "", "--strict-mcp-config", "--disable-slash-commands", "--output-format", "json"]
TAG = os.environ.get("RUNTAG", "clean")
SP = {}
for l in open(os.path.join(P, "raw", "studies_pc_after_2024-09-20.jsonl")):
    j = json.loads(l)["protocolSection"]; s_ = j.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {})
    SP[j["identificationModule"]["nctId"]] = f"{s_.get('name', 'not stated')} ({s_.get('class', 'class not stated')})"
# ---- deterministic drug masking ----
DRUGTYPES = r"(?:Drug|Biological|Dietary Supplement|Combination Product|Genetic)"
STOP = set("""mg mcg µg ug g kg ml iu tablet tablets capsule capsules injection injectable oral dose doses dosing extended immediate release solution subcutaneous
intravenous iv sc po standard care of and with the high low daily once twice weekly monthly ir er sr xr xl hcl hydrochloride sodium potassium acid free
fixed combination matching active study drug product treatment arm group form formulation infusion film coated cream gel spray nasal inhaled topical
plus vs or to in for a an mono therapy therapies human recombinant artificial""".split())
DRUGT = {"DRUG", "BIOLOGICAL", "DIETARY_SUPPLEMENT", "COMBINATION_PRODUCT", "GENETIC"}
CAPS_OK = set("AI QD BID TID QW II III IV IR ER SR XR DB OL MDI PBM HFPEF CKD PH PAH HF TTCW PVR LS MBE MMRM HBA LDL HDL BMI SC PO IV MG ML RCT US EU UK".split())
CODE = re.compile(r"\b[A-Z]{1,6}-?\d{3,}[A-Z0-9-]*\b")
def names_of(arms):
    out = []
    for m in re.finditer(DRUGTYPES + r":\s*([^|,]+?)(?=\s*(?:\|\||,\s*[A-Z][A-Za-z ]+:|$))", str(arms)):
        n = m.group(1).strip()
        if not re.search(r"placebo|sham|saline|vehicle|dummy|standard|usual|supportive|artificial tear", n, re.I): out.append(n)
    return out
def masker(r):
    toks = {}; letters = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    ivs, ivt = str(r.exp_ivs).split("|"), str(r.exp_iv_types).split("|")
    extra = [n for n, t in zip(ivs, ivt) if len(ivs) == len(ivt) and t in DRUGT and n and not re.search(r"placebo|sham|saline|vehicle|standard|usual|supportive|artificial tear", n, re.I)]
    full = {}
    for n in names_of(r.arms_text) + extra:
        words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", n) if w.lower() not in STOP and not re.fullmatch(r"\d+", w)]
        if not words: continue
        key = words[0].lower()
        lab = next((toks[w.lower()] for w in words if w.lower() in toks), None) or f"Drug {next(letters)}"
        for w in words: toks.setdefault(w.lower(), lab)
        full.setdefault(re.sub(r"[^a-z]", "", re.sub(r"\d+(\.\d+)?\s*(mg|mcg|µg|g|ml|iu)\b", "", n.lower())), lab)
    text = " ".join(str(getattr(r, c)) for c in ("title", "arms_text", "exp_label", "cmp_label", "outcome_description"))
    for m in re.finditer(r"\b([A-Za-z][\w-]+)\s*\(([A-Z][A-Z0-9-]{1,11})\)", text):       # "Orforglipron (LY3502970)" → abbreviation joins its name
        if m.group(1).lower() in toks: toks.setdefault(m.group(2).lower(), toks[m.group(1).lower()])
    for t in set(re.findall(r"\b[A-Z]{2,5}\b", str(r.exp_label) + " " + str(r.cmp_label) + " " + str(r.arms_text) + " " + str(r.title))) - CAPS_OK:   # "OCA", "BZF": letters in order inside a masked name
        for nm, lab in full.items():
            if t[0].lower() == nm[0] and re.search(".*".join(map(re.escape, t.lower())), nm): toks.setdefault(t.lower(), lab); break
    pat = re.compile(r"\b(" + "|".join(sorted(map(re.escape, toks), key=len, reverse=True)) + r")\b", re.I) if toks else None
    def f(s):
        s = str(s)
        if pat: s = pat.sub(lambda m: toks[m.group(1).lower()], s)
        return CODE.sub("Drug-code", s)
    return f, toks

COND = {"FULL": {}, "NO_PHASE": {"phase": 0}, "NO_ENROLL": {"enroll": 0}, "NO_COND": {"cond": 0}, "NO_TITLE": {"title": 0}, "NO_ARMS": {"arms": 0},
        "NO_OUTDESC": {"odesc": 0, "otime": 0}, "MASK_DRUG": {"mask": 1}, "PLUS_SPONSOR": {"sponsor": 1},
        "OUTCOME_ONLY": {"title": 0, "phase": 0, "enroll": 0, "cond": 0, "arms": 0, "mask": 1, "labels": "generic"},
        "DRUG_OUTCOME": {"title": 0, "phase": 0, "enroll": 0, "arms": 0, "odesc": 0, "otime": 0}}
CMPNAME = {"placebo": "placebo", "active": "active comparator", "no_intervention": "no intervention", "usual_care": "usual care", "sham": "sham", "dose": "different dose"}
def context(r, c):
    """registration lines (no question) + experimental / comparator labels, for condition c of COND"""
    o = dict(title=1, phase=1, enroll=1, cond=1, arms=1, odesc=1, otime=1, sponsor=0, mask=0, labels="raw"); o.update(COND[c])
    f = masker(r)[0] if o["mask"] else str
    if o["labels"] == "generic": E, C = "experimental arm", f"control arm ({CMPNAME.get(str(r.cmp_type), str(r.cmp_type).replace('_', ' '))})"
    else: E, C = f(r.exp_label), f(r.cmp_label)
    enr = f"{int(r.enrollment)}" if pd.notna(r.enrollment) else "not stated"
    L = []
    if o["title"]: L.append(f"Title: {f(r.title)}")
    meta = ([f"Phase: {r.phase}."] if o["phase"] else []) + ([f"Enrollment: {enr}."] if o["enroll"] else []) + ([f"Conditions: {f(r.conditions)}"] if o["cond"] else [])
    if meta: L.append(" ".join(meta))
    if o["sponsor"]: L.append(f"Lead sponsor: {SP.get(r.nct, 'not stated')}")
    if o["arms"]: L.append(f"Arms: {f(r.arms_text)}")
    L.append(f"Outcome measure: {f(r.outcome_measure)}")
    if o["odesc"]: L.append(f"Description: {f(str(r.outcome_description)[:300])}")
    if o["otime"]: L.append(f"Time frame: {r.outcome_timeframe}")
    return L, E, C

def call(prompt, model, timeout=240):
    """one clean CLI call; returns (parsed JSON dict or {}, raw result text, models used, web requests, input tokens incl. cache)"""
    import subprocess
    p = subprocess.run([CLI, "-p", "--model", model] + FLAGS + [prompt], capture_output=True, text=True, timeout=timeout, env=ENV, cwd=CLEAN_CWD)
    d = json.loads(p.stdout); res = d.get("result", ""); m = re.search(r"\{.*\}", res, re.S)
    try: j = json.loads(m.group(0)) if m else {}
    except Exception: j = {}
    u = d.get("usage", {}) or {}; web = (u.get("server_tool_use") or {})
    intok = sum(int(u.get(k, 0) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    return j, res, list((d.get("modelUsage") or {}).keys()), web.get("web_search_requests", 0) + web.get("web_fetch_requests", 0), intok
