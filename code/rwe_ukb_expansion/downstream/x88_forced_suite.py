"""Like-for-like forced choice (2026-12-08, review W6): the d43 frontier sample asked to the Qwen models exactly as the API models saw it
(the line 'C. no clear difference' removed, 'Answer (A or B):'), asked order only. Writes suite_forced.json (mode 600) for d10_eval.py;
x87_frontier_fc_diffs.py scores it (out/fc2_<run>.json)."""
import json, os, sys
H = os.path.dirname(os.path.abspath(__file__)) + "/"
src = open(H + "d43_frontier_paper_baseline.py").read(); sys.argv = [sys.argv[0], "--report"]
exec(src[src.index("import json, os, re"):src.index("CACHE =")])           # S, rule, samp, forced() exactly as in d43
xs = [x for s in ("uw_rule_right", "uw_rule_wrong", "ux") for x in samp[s]]
out = [dict(x, messages=forced(x["messages"], False), n_opt=2, swap=False) for x in xs]
p = H + "suite_forced.json"; json.dump(out, open(p, "w")); os.chmod(p, 0o600); print(len(out), "items ->", p)
print(out[0]["messages"][1]["content"][-300:])
