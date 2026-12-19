#!/usr/bin/env python3
"""Find semicolons, colons and dashes used as punctuation in a paper's prose and captions (project rule 2026-12-11: none of them, anywhere).
Skipped: comments, LaTeX syntax that carries a colon (label, ref, cite, input, includegraphics, url), mathematics, TikZ pictures, the bodies of tabular environments
(numeric ranges and placeholders in cells), and question texts quoted verbatim (files in VERBATIM and \\exq{...} / example environments).
Usage: check_punct.py <paper dir> [-v]  ->  count per file; -v prints every hit with its line."""
import re, sys, glob, os
D = sys.argv[1].rstrip("/"); V = "-v" in sys.argv
VERBATIM = {"generated/examples.tex", "generated/example_question.tex"}          # verbatim question texts of the banks
SKIPNUM = re.compile(r"generated/(numbers[^/]*|deltas|compute)\.tex$")            # macro files: no prose
def clean(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = re.sub(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", lambda m: "\n" * m.group(0).count("\n"), t, flags=re.S)
    t = re.sub(r"\\begin\{tabular\*?\}.*?\\end\{tabular\*?\}", lambda m: "\n" * m.group(0).count("\n"), t, flags=re.S)
    t = re.sub(r"\\(label|ref|eqref|autoref|pageref|cite[a-z]*|input|bibliography|bibliographystyle|url|usepackage|documentclass|definecolor|hypersetup)(\[[^\]]*\])*\{[^}]*\}", "", t)
    t = re.sub(r"\\includegraphics(\[[^\]]*\])?\{[^}]*\}", "", t)
    t = re.sub(r"\$\$.*?\$\$|\$[^$]*\$|\\\[.*?\\\]|\\\(.*?\\\)", lambda m: " " * 0, t, flags=re.S)
    return t
PAT = re.compile(r";|:|---|--|–|—")
tot = 0
for f in sorted(glob.glob(D + "/sections/*.tex") + glob.glob(D + "/generated/*.tex") + glob.glob(D + "/figures/*.tex") + [D + "/main.tex"]):
    rel = os.path.relpath(f, D)
    if rel in VERBATIM or SKIPNUM.search(rel): continue
    hits = [(i + 1, l) for i, l in enumerate(clean(open(f).read()).split("\n")) if PAT.search(l)]
    n = sum(len(PAT.findall(l)) for _, l in hits); tot += n
    if n: print(f"{rel:36s} {n:4d}")
    if V:
        for i, l in hits:
            for m in PAT.finditer(l): print(f"   {i:4d}  …{l[max(0, m.start() - 60):m.end() + 40].strip()}")
print("TOTAL", tot)
