#!/usr/bin/env python3
"""One-time repair of the stored frontier answers (audit S10, 2026-12-12).
Every record of out/frontier*_calls.jsonl gets its letter from the strict parser (frontier_parse.py); the letter of the old parser (first standalone letter
anywhere in the reply) is kept as letter_old. A record whose reply neither leads nor ends with an answer becomes unparsed.
REASK files (UK Biobank / FinnGen question text, Sonnet and Haiku only): unparsed records are moved to out/frontier_unparsed_moved.jsonl and leave the cache,
so that the producing script asks them once more and stores the full reply (2,000 characters). Other files keep the record with letter None (it counts as
wrong, as the scripts already state for unparsed replies): frontier_calls.jsonl holds Opus calls, which are no longer made, and frontier_v3_calls.jsonl belongs
to the causal paper, whose producers take run-specific arguments.
Usage: python x90_frontier_reparse.py [--apply]   (without --apply: counts only)"""
import json, os, sys, glob, collections
import frontier_parse as FP
H = os.path.dirname(os.path.abspath(__file__)) + "/"; APPLY = "--apply" in sys.argv
REASK = {"frontier_paper_calls.jsonl": "AB", "frontier_paper3_calls.jsonl": "ABC", "frontier_paper3_rule_calls.jsonl": "ABC", "frontier_long_calls.jsonl": "ABC",
         "frontier_sub_calls.jsonl": "ABC", "frontier_sub2_calls.jsonl": "ABC", "frontier_fin_calls.jsonl": "ABC"}
KEEP = {"frontier_calls.jsonl": ("ABC", 300), "frontier_v3_calls.jsonl": ("ABC", 200)}
REPORT = {}
for f in sorted(glob.glob(H + "out/frontier*calls.jsonl")):
    name = os.path.basename(f); allowed, cap0 = (REASK[name], 200) if name in REASK else KEEP[name]
    rows = [json.loads(l) for l in open(f) if l.strip()]; keep, moved = [], []; c = collections.Counter()
    for r in rows:
        cap = r.get("cap", cap0); old = r["letter_old"] if "letter_old" in r else r.get("letter"); new = FP.parse(r.get("reply"), allowed, cap); st = FP.status(r.get("reply"), allowed, cap)
        c[st] += 1; c["changed"] += new != old; assert new is None or old is None or new == old or "letter_old" in r, (name, r.get("reply"))
        r = dict(r, letter=new, letter_old=old)
        if new is None and name in REASK and (r.get("reply") or "").strip() and ("sonnet" in r["model"] or "haiku" in r["model"]): moved.append(dict(r, file=name)); c["moved for re-asking"] += 1
        else: keep.append(r)
    REPORT[name] = dict(n=len(rows), **c); print(f"{name:34s}", REPORT[name])
    if APPLY:
        with open(f + ".tmp", "w") as o: o.write("".join(json.dumps(r) + "\n" for r in keep))
        os.chmod(f + ".tmp", 0o600); os.replace(f + ".tmp", f)
        if moved:
            with open(H + "out/frontier_unparsed_moved.jsonl", "a") as o: o.write("".join(json.dumps(r) + "\n" for r in moved))
            os.chmod(H + "out/frontier_unparsed_moved.jsonl", 0o600)
if APPLY: json.dump(REPORT, open(H + "out/frontier_reparse.json", "w"), indent=1)
print("applied" if APPLY else "dry run (use --apply)")
