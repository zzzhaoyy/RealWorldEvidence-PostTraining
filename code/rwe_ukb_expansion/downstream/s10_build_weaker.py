#!/usr/bin/env python3
"""The same test questions asked the other way round: 'which is WEAKER (closer to no effect)?' (2026-12-03).
Training only ever asks for the STRONGER of two effects. If the trained model understands the question, it should flip its answer; if it learned a habit
'pick the option that looks more strongly associated', it will keep the old answer and be wrong. The comparative phrase of every question stem is replaced by
its opposite (closed list below, one rule per wording, every test question must match exactly one rule); the true answer swaps A <-> B, 'no clear
difference' stays. Options, order and everything else unchanged. Real test questions of unseen entities; no answer is invented.
Output: suite_weaker.json (same item format as suite.json; sets ukb_test_within_weak, ...), read with d10_eval.py --suite."""
import json, re, copy, collections
H = "/path/to/workspace/rwe_ukb_expansion_20261130/downstream/"
RULES = [  # (old phrase, new phrase)
 ("is the age- and sex-standardised rate ratio (patients with the condition versus patients without) further from 1?", "is the age- and sex-standardised rate ratio (patients with the condition versus patients without) closer to 1?"),
 ("is tied to it more strongly (age- and sex-standardised odds ratio further from 1)?", "is tied to it less strongly (age- and sex-standardised odds ratio closer to 1)?"),
 ("is the age- and sex-standardised rate ratio (adults who had the condition at baseline versus adults who had not) further from 1?", "is the age- and sex-standardised rate ratio (adults who had the condition at baseline versus adults who had not) closer to 1?"),
 ("is the age- and sex-standardised rate ratio further from 1?", "is the age- and sex-standardised rate ratio closer to 1?"),
 ("go with a larger standardised mean difference in this measurement (absolute size)?", "go with a smaller standardised mean difference in this measurement (absolute size)?"),
 ("predicts it more strongly (hazard ratio per SD further from 1, adjusted for age and sex)?", "predicts it less strongly (hazard ratio per SD closer to 1, adjusted for age and sex)?"),
 ("Which measurement differs more between the two groups (standardised mean difference, in absolute size)?", "Which measurement differs less between the two groups (standardised mean difference, in absolute size)?"),
 ("does it predict more strongly as a new diagnosis after baseline (hazard ratio per SD further from 1, adjusted for age and sex)?", "does it predict less strongly as a new diagnosis after baseline (hazard ratio per SD closer to 1, adjusted for age and sex)?"),
 ("is the age- and sex-standardised risk ratio of death (patients with the condition versus patients without) further from 1?", "is the age- and sex-standardised risk ratio of death (patients with the condition versus patients without) closer to 1?"),
 ("is it tied more strongly (per-allele odds ratio further from 1)?", "is it tied less strongly (per-allele odds ratio closer to 1)?"),
 ("is tied to it more strongly (per-allele odds ratio further from 1)?", "is tied to it less strongly (per-allele odds ratio closer to 1)?"),
 ("is the variant tied more strongly (per-allele odds ratio further from 1)?", "is the variant tied less strongly (per-allele odds ratio closer to 1)?"),
 ("does it change more, relative to matched people who did not start the drug (in SD units, absolute size)?", "does it change less, relative to matched people who did not start the drug (in SD units, absolute size)?"),
 ("is the per-allele effect larger in absolute size (in SD units)?", "is the per-allele effect smaller in absolute size (in SD units)?"),
 ("is the per-allele effect on it larger in absolute size (in SD units)?", "is the per-allele effect on it smaller in absolute size (in SD units)?"),
 ("changes more after the first prescription, relative to matched people who did not start it (in SD units, absolute size)?", "changes less after the first prescription, relative to matched people who did not start it (in SD units, absolute size)?"),
]
S = json.load(open(H + "suite.json")); OUT = []; used = collections.Counter(); bad = []
for x in S:
    if x["set"] not in ("ukb_test_within", "ukb_test_cross", "mimic_test_within", "mimic_test_cross"): continue
    u = x["messages"][1]["content"]; stem, rest = u.split("\n\nOptions:", 1); hits = [i for i, (o, n) in enumerate(RULES) if o in stem]
    if len(hits) != 1: bad.append((x["id"], hits)); continue
    o, n = RULES[hits[0]]; used[hits[0]] += 1; y = copy.deepcopy(x)
    y["messages"][1]["content"] = stem.replace(o, n) + "\n\nOptions:" + rest; y["set"] = x["set"] + "_weak"; y["id"] = x["id"] + "|weak"; y["gold"] = {0: 1, 1: 0, 2: 2}[x["gold"]]
    y["meta"] = dict(x["meta"], weak_of=x["id"]); OUT.append(y)
assert not bad, bad[:5]
json.dump(OUT, open(H + "suite_weaker.json", "w")); print(len(OUT), "questions;", "rules used:", dict(sorted(used.items()))); print(OUT[0]["messages"][1]["content"][:600])
