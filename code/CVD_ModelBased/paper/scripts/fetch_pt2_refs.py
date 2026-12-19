#!/usr/bin/env python3
"""References added for the post-training paper (v2). Every entry is built from arXiv API metadata (title, authors, year) and kept only if the returned title contains the
expected words; nothing is typed from memory. Output: <paper dir>/references.bib = the verified file of the earlier draft + the new entries; <paper dir>/generated/pt2_refs.json.
Usage: python fetch_pt2_refs.py <paper dir> <earlier references.bib>"""
import sys, json, re, urllib.request, xml.etree.ElementTree as ET
P = sys.argv[1].rstrip("/"); OLD = open(sys.argv[2]).read()
REFS = [("fesser2026posttraining", "2606.16517", ["post-training", "biological reasoning"]), ("zhang2025medrlvr", "2502.19655", ["med-rlvr"]), ("lin2025ehrmind", "2505.24105", ["ehr", "reinforcement"]),
        ("liu2025alphamed", "2505.17952", ["medical", "reasoning"]), ("owkinzero2025", "2508.16315", ["owkinzero"]), ("narayanan2025ether0", "2506.17238", ["chemistry"]), ("fang2025cello1", "2506.02911", ["cell-o1"]),
        ("dementiar1", "2601.03018", ["dementia"]), ("kansal2026kgreward", "2601.15160", ["knowledge graph", "reward"]), ("pertmind2026", "2608.16419", ["pert"]), ("xu2025medagentgym", "2506.04405", ["medagentgym"]),
        ("turtel2025outcome", "2505.17989", ["outcome-based", "predict the future"]), ("chu2025sftrl", "2501.17161", ["sft memorizes"]), ("shao2024deepseekmath", "2402.03300", ["deepseekmath"]),
        ("qwen25", "2412.15115", ["qwen2.5"]), ("qwen3", "2505.09388", ["qwen3"]), ("jin2021medqa", "2009.13081", ["what disease does this patient have"]), ("jin2019pubmedqa", "1909.06146", ["pubmedqa"]),
        ("pal2022medmcqa", "2203.14371", ["medmcqa"]), ("biomirage2026", "2610.00898", ["biological reasoning models", "inputs"]), ("plausibility2026", "2606.01042", ["plausibility"]),
        ("ovadia2023finetuning", "2312.05934", ["fine-tuning or retrieval"]), ("berglund2023reversal", "2309.12288", ["reversal curse"]), ("yang2024synthetic", "2409.07431", ["synthetic continued pretraining"]),
        ("jiang2024knowledgelearners", "2402.12847", ["knowledge learners"]), ("allenzhu2023knowledge", "2309.14316", ["knowledge storage and extraction"])]
url = "http://export.arxiv.org/api/query?max_results=100&id_list=" + ",".join(i for _, i, _ in REFS)
xml = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "reference-metadata-check/1.0"}), timeout=90).read(); A = "{http://www.w3.org/2005/Atom}"; got = {}
for e in ET.fromstring(xml).findall(A + "entry"):
    i = re.sub(r"v\d+$", "", e.find(A + "id").text.rsplit("/abs/", 1)[-1]); got[i] = dict(title=" ".join(e.find(A + "title").text.split()), authors=[a.find(A + "name").text.strip() for a in e.findall(A + "author") if any(c.isalpha() for c in a.find(A + "name").text)], year=e.find(A + "published").text[:4], cat=(e.find("{http://arxiv.org/schemas/atom}primary_category").attrib["term"]))
def tex(s): return s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_").replace("#", r"\#")
new, rec = [], []
for key, i, words in REFS:
    g = got.get(i)
    if not g: print("MISSING", key, i); rec.append(dict(key=key, id=i, status="missing")); continue
    ok = all(w in g["title"].lower() for w in words); rec.append(dict(key=key, id=i, status="ok" if ok else "TITLE MISMATCH", **g)); print(("ok   " if ok else "DROP ") + key, i, "|", g["title"][:90], "|", g["authors"][0], f"(+{len(g['authors']) - 1})", g["year"])
    if ok and ("{" + key + ",") not in OLD: new.append("@misc{%s,\n  title = {{%s}},\n  author = {%s},\n  year = {%s},\n  eprint = {%s},\n  archivePrefix = {arXiv},\n  primaryClass = {%s},\n  note = {arXiv:%s}\n}\n" % (key, tex(g["title"]), " and ".join(tex(a) for a in g["authors"]), g["year"], i, g["cat"], i))
open(P + "/references.bib", "w").write(OLD.rstrip() + "\n\n% ---- added for the post-training paper v2 (scripts/fetch_pt2_refs.py; arXiv API metadata, title-checked)\n" + "\n".join(new)); json.dump(rec, open(P + "/generated/pt2_refs.json", "w"), indent=1)
print(len(new), "entries added ->", P + "/references.bib")
