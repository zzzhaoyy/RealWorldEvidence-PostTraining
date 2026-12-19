#!/usr/bin/env python3
"""Context questions, the complement: STABLE pairs. The same pair-form question inside the two groups of one grouping variable, kept when the two verified
answers are THE SAME (2026-12-18).
Why: every pair of cx10_build.py has two different answers, so a model that learnt 'the two groups always differ' would look good there. On stable pairs
that habit fails, and a model that ignores the group can be right on both questions when it knows the answer. Reported next to the flip pairs, and the two
kinds together give the balanced score (pair accuracy over flip and stable pairs).
Same cells, verdict rules, wording and entity split as cx10_build.py (its source is read, nothing is re-estimated). For every form and bank the number of
stable pairs equals the number of flip pairs of cx10_build.py where the data allow it: first from the same entity, family and grouping variable, then from
the rest, in a fixed hash order.
Output: multihop/suite_cx_stable.json (held-out entities), multihop/suite_cx_stable_train.json (training entities), multihop/out/cs_info.json
Usage: python cx13_stable_build.py"""
import collections, hashlib, itertools, json, os, random, sys
HERE = os.path.dirname(os.path.abspath(__file__)) + "/"; D = "/path/to/workspace/CVD_ModelBased/discovery/"; sys.path.insert(0, D); import dv_spec as S
SRC = open(HERE + "cx10_build.py").read().split("\n")
def block(start, end):
    i = next(k for k, l in enumerate(SRC) if l.startswith(start)); j = next(k for k, l in enumerate(SRC) if k > i and l.startswith(end)); return "\n".join(SRC[i:j])
exec(block("T2 = json.load", "OBJ = []"))          # everything of cx10_build.py before its question loop: cells, verdict helpers, wording
FLIP = collections.Counter(); FKEY = set()
for f in ("suite_cx.json", "suite_cx_train.json"):
    for x in json.load(open(HERE + f)):
        m = x["meta"]
        if m["form"] in ("pick3", "cmp", "size", "evid") and m["group"] == 0:
            pid = m["pair"].split("|")[1]; FLIP[(m["bank"], m["form"], pid, m["fam"], m["mod"])] += 1; FKEY.add(m["pair"])
CAND = collections.defaultdict(list)       # (bank, form) -> candidates dict(form, pid, fam, mod, key, stem, options, names, gold)
for (pid, fam, mod), ts in sorted(BY.items()):
    ts = sorted(t for t in ts if allowed(pid, t)); K4 = lambda t: (pid, fam, t, mod); bank = "train" if T2[pid]["split"] == "train" else "held"
    def add(form, key, stem, shown_opts, names, gold): CAND[(bank, form)].append(dict(form=form, pid=pid, fam=fam, mod=mod, key=f"{pid}|{fam}|{mod}|{key}", stem=stem, options=shown_opts, names=names, gold=gold))
    for trio in itertools.combinations(ts, 3) if len(ts) <= 12 else []:
        ks = [K4(t) for t in trio]; w0, w1 = winner(ks, 0), winner(ks, 1)
        if w0 is None or w1 is None or w0 != w1: continue
        o = order(f"{pid}|{fam}|{mod}|{trio}", trio); add("pick3", "+".join(sorted(trio)), PICK[fam](pid), [tshow(fam, t) for t in o], o, o.index(w0[2]))
    for a, b in itertools.combinations(ts, 2):
        v0, v1 = versus(K4(a), K4(b), 0), versus(K4(a), K4(b), 1)
        if v0 is None or v1 is None or v0 != v1: continue
        o = order(f"{pid}|{fam}|{mod}|{a}|{b}", [a, b]); add("cmp", f"{a}+{b}", PICK[fam](pid), [tshow(fam, t) for t in o] + ["no clear difference"], o + ["no clear difference"], 2 if v0 == 2 else o.index((a, b)[v0]))
    for t in ts:
        if fam == "C2D":
            b0, b1 = band(K4(t), 0), band(K4(t), 1)
            if b0 is not None and b0 == b1: add("size", t, SIZE_Q(pid, t), SIZE_OPT, SIZE_OPT, b0)
        s0, s1 = shown(K4(t), 0), shown(K4(t), 1)
        if s0 is not None and s0 == s1: add("evid", t, EVID_Q(fam, pid, t), EVID_OPT, EVID_OPT, 0 if s0 else 1)
OUT = []; info = {}
for (bank, form), L in sorted(CAND.items()):
    L = [o for o in L if f"{form}|{o['key']}" not in FKEY]; need = sum(n for k, n in FLIP.items() if k[0] == bank and k[1] == form); take = []; left = []
    per = collections.defaultdict(list)
    for o in sorted(L, key=lambda o: hsh("cs|" + o["form"] + "|" + o["key"])): per[(o["pid"], o["fam"], o["mod"])].append(o)
    for k, os_ in per.items(): n = FLIP.get((bank, form) + k, 0); take += os_[:n]; left += os_[n:]
    take += sorted(left, key=lambda o: hsh("csfill|" + o["form"] + "|" + o["key"]))[:max(0, need - len(take))]
    info[f"{bank}|{form}"] = dict(flip_pairs=need, stable_candidates=len(L), stable_taken=len(take), gold=dict(collections.Counter(o["names"][o["gold"]] if form in ("evid", "size") else ("no clear difference" if o["names"][o["gold"]] == "no clear difference" else "a target") for o in take)))
    for o in take:
        for g in (0, 1):
            stem = head(o["fam"], "One finding") + "\n\n" + cap1(o["stem"].format(G=GROUP[o["mod"]][g]))
            OUT.append(dict(base, bench="Context questions, stable pairs (UK Biobank)", id=f"cs|{o['form']}|{o['key']}|g{g}", task=f"cs/{o['form']}", labels=list(LET[:len(o["options"])]), user=mc(stem, o["options"]), gold=o["gold"],
                            meta=meta_of(o["pid"], o["fam"], o["mod"], o["form"], group=g, pair=f"{o['form']}|{o['key']}", names=o["names"], gold_name=o["names"][o["gold"]], twin_gold=o["names"][o["gold"]], stable=True)))
assert len({x["id"] for x in OUT}) == len(OUT)
EV = [x for x in OUT if x["meta"]["bank"] == "held"]; TR = [x for x in OUT if x["meta"]["bank"] == "train"]
assert not ({x["meta"]["cluster"] for x in EV} & {x["meta"]["cluster"] for x in TR})
json.dump(EV, open(HERE + "suite_cx_stable.json", "w")); json.dump(TR, open(HERE + "suite_cx_stable_train.json", "w"))
I = dict(pairs=info, held=dict(collections.Counter(x["task"] for x in EV)), train=dict(collections.Counter(x["task"] for x in TR)), held_entities=len({x["meta"]["start"] for x in EV}))
json.dump(I, open(HERE + "out/cs_info.json", "w"), indent=1); print(json.dumps(I, indent=1))
