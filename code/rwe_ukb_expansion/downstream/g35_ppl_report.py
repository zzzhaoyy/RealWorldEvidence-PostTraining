#!/usr/bin/env python3
"""Development report of the perplexity-selection attempts (g23_ppl_loop.py): g30_report.py executed from source with the list of pairs replaced
(every PPL arm minus BAL, minus BALU, minus PPLL) and the output moved to out/g_ppl_report.json. Development test only, not confirmatory."""
import os
H = os.path.dirname(os.path.abspath(__file__)) + "/"; src = open(H + "g30_report.py").read()
P = ("PPLH", "PPLS", "PPLB", "PPLL", "PPLR", "PPLE", "PPLA", "PPLX", "PPLT")
a = src.index("PAIRS = (("); b = src.index("\n", a)
pairs = [(p, "BAL") for p in P] + [(p, "BALU") for p in P] + [(p, "PPLL") for p in P if p != "PPLL"] + [("BALU", "BAL")]
src = src[:a] + "PAIRS = " + repr(tuple(pairs)) + src[b:]
old = 'open(H + "out/g_report.json", "w")'; assert src.count(old) == 1; src = src.replace(old, 'open(H + "out/g_ppl_report.json", "w")')
exec(compile(src, H + "g30_report.py", "exec"), {"__name__": "__main__", "__file__": H + "g30_report.py"})
