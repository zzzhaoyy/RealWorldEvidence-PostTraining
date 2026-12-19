#!/usr/bin/env python3
"""Motivation figure of the post-training paper (Figure 1, full width).
Rewritten 2026-12-18 (request: the motivation of the paper is that drug discovery, clinical trial design and diagnosis need cohort-specific answers, that is,
answers for a named group of people; show such questions, the ones the paper trains and tests on, in Figure 1). The version before that showed three
questions without a group for two of them (LPA variant against two diseases, two drug classes on eGFR, APOE by smoking).

Three real UK Biobank test questions that ask in which of two groups of people an effect is stronger, or whether there is no clear difference
(rwe_ukb_expansion_20261130/downstream/d60_context_examples.py: the pool rule, the fixed family-to-use map and the three picks are documented there), one per use:
drug discovery, trial design, diagnosis. One column per question, one row per source:
  row 1  what the three untrained open models answer (position-free answer, as in the paper's tables),
  row 2  what the two frontier models answer closed-book (asked order; the script asserts that the swapped order gives the same answer),
  row 3  what the cohorts show: the answer by the bank's rule (green tag) and the effect inside each of the two groups, pooled over the two held-out regions of
         each cohort with 95% intervals (filled circle UK Biobank, open diamond All of Us when the All of Us export has that contrast).
Bottom strip: all 587 questions of that kind, three-option accuracy of the five models, with the best fixed answer as the reference.
Nothing is typed by hand: every number is read from downstream/out/context_examples.json; the script also writes generated/numbers_motivation.tex (macros \\nmot*).
Output: <paper dir>/figures/pt2_motivation.{svg,pdf} + figures/preview/pt2_motivation.png.   Usage: python pt2_motivation_figure.py <paper dir>"""
import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pt2_figkit import Cv, C, tw
P = sys.argv[1].rstrip("/"); OUT = P + "/figures"
J = json.load(open("/path/to/workspace/rwe_ukb_expansion_20261130/downstream/out/context_examples.json")); E = J["examples"]; GEN = J["general"]
NONE = "no clear difference"
# the condensed texts below say exactly this
assert E["Drug discovery"]["id"] == "G_rs10455872|G2D|myocardial_infarction|diabetes" and E["Drug discovery"]["gold"] == NONE
assert E["Trial design"]["id"] == "C_angina|C2D|mace|age" and E["Trial design"]["gold"] == "people younger than 60 at baseline"
assert E["Diagnosis"]["id"] == "C_ischaemic_heart_disease|B2C|hdl|obesity" and E["Diagnosis"]["gold"] == NONE
for e in E.values():
    assert e["split"] == "test" and e["frontier_same_in_both_orders"] and all(t == e["gold"] for t in e["trained"])          # the caption says: unseen entities, and the post-trained model answers all three
    assert len({v["position_free"] for v in e["open"].values()}) == 1 and len({v["asked"] for v in e["frontier"].values()}) == 1   # one tag per row: the models of a row agree
    assert all(v["position_free"] != e["gold"] for v in e["open"].values())                                                     # the caption says: the open models miss all three
    assert e["aou"] is None or e["aou_same_answer"]                                                                             # the caption says: All of Us gives the same answer where it has the contrast
CXS, CWD = (232, 488, 744), 236                       # left edge and content width of the three question columns
RO, RF, RP = 96, 123, 27                              # baselines of the open-model row and of the frontier row; row pitch
E1 = 157                                              # baseline of the cohort answer; the two groups follow at E1 + RP and E1 + 2 RP
c = Cv(1000, 302)
def crowd(x, y, col, k=1.0):
    """three people, the middle one in front: a population"""
    for dx, sc in ((-9 * k, 0.8 * k), (9 * k, 0.8 * k), (0, 1.0 * k)):
        c.add(f'<circle cx="{x + dx:.1f}" cy="{y - 7 * sc:.1f}" r="{3.9 * sc:.1f}" fill="{col}" stroke="#fff" stroke-width="1.2"/><path d="M{x + dx - 6.5 * sc:.1f} {y + 6 * k:.1f} Q{x + dx:.1f} {y - 4.5 * sc:.1f} {x + dx + 6.5 * sc:.1f} {y + 6 * k:.1f} Z" fill="{col}" stroke="#fff" stroke-width="1.2"/>')
def tag(x, y, t, col, ok):
    """filled answer tag with a white tick or cross; (x, y) = left end and text baseline; returns the width"""
    w = tw(t, 14.5, "bold") + 40; c.rrect(x, y - 16, w, 23, 11.5, col); c.text(x + 11, y, t, 14.5, "bold", "#fff")
    xm = x + w - 15; yy = y - 4.5
    if ok: c.add(f'<path d="M{xm - 5:.1f} {yy:.1f} L{xm - 1.5:.1f} {yy + 3.5:.1f} L{xm + 5:.1f} {yy - 3.5:.1f}" stroke="#fff" stroke-width="2.3" fill="none" stroke-linecap="round" stroke-linejoin="round"/>')
    else: c.add(f'<path d="M{xm - 4:.1f} {yy - 4:.1f} L{xm + 4:.1f} {yy + 4:.1f} M{xm + 4:.1f} {yy - 4:.1f} L{xm - 4:.1f} {yy + 4:.1f}" stroke="#fff" stroke-width="2.3" stroke-linecap="round"/>')
    return w
# ---- the three sources, as row titles: two kinds of language model against real-world evidence
TS, XT, XE = 17, 44, CXS[0] - 20                      # title size, left edge of the title text, right limit of the title column
for y, t in ((RO, "Open LLMs"), (RF, "Frontier LLMs")):
    c.bot(27, y - 6, C["q"], 0.92, smile=False); assert XT + tw(t, TS, "bold") <= XE; c.text(XT, y, t, TS, "bold")
crowd(27, E1 - 6, C["g"], 1.1); assert XT + tw("Real-world evidence", TS, "bold") <= XE; c.text(XT, E1, "Real-world evidence", TS, "bold")
c.dot(XT + 4, E1 + RP - 5, C["d"], 4.0, sw=0); c.text(XT + 12, E1 + RP, "UK Biobank", 14.5, fill=C["ink2"]); xd = XT + 12 + tw("UK Biobank", 14.5) + 13
c.diamond(xd, E1 + RP - 5, C["d"], 4.6, hollow=True); c.text(xd + 9, E1 + RP, "All of Us", 14.5, fill=C["ink2"]); assert xd + 9 + tw("All of Us", 14.5) <= XE + 2
def column(cx, kind, topic, q, ex, show, axis, unit, icon):
    opts = ex["options"]; g = ex["gold"]; sh = lambda o: show.get(o, o)
    c.rrect(cx - 14, 4, 4.5, E1 + 2 * RP + 26 - 4, 2.2, C["q"])                             # colour bar of the example
    icon(cx + 13, 15); c.text(cx + 31, 21, kind, 17, "bold", C["q"])                        # what the question is used for (the use of its family, d60 USE)
    c.text(cx, 45, topic, 15.5, "bold"); assert tw(topic, 15.5, "bold") <= CWD and tw(q, 14.5) <= (CWD if cx != CXS[-1] else 246), (q, tw(q, 14.5)); c.text(cx, 65, q, 14.5)
    for y, a, n in ((RO, next(iter(ex["open"].values()))["position_free"], len(ex["open"])), (RF, next(iter(ex["frontier"].values()))["asked"], len(ex["frontier"]))):   # rows 1 and 2
        w = tag(cx, y, sh(a), C["g"] if a == g else C["j"], a == g); c.text(cx + w + 8, y, f"{n} of {n}", 14.5, fill=C["ink2"]); assert w + 8 + tw("3 of 3", 14.5) <= CWD, (q, a)
    tag(cx, E1, sh(g), C["g"], True)                                                        # row 3: the cohort answer, then the effect inside each group
    lo, hi, ticks, ref = axis; x0, x1 = cx + 142, cx + 222
    def sx(u): return x0 + (u - lo) / (hi - lo) * (x1 - x0)
    c.line(sx(ref), E1 + RP - 17, sx(ref), E1 + 2 * RP + 9, C["line"], 1.2, "3 3")
    for i, o in enumerate(opts[:2]):
        y = E1 + (i + 1) * RP; col = C["g"] if o == g else C["d"]
        c.text(cx + 11, y, sh(o), 14.5); assert cx + 11 + tw(sh(o), 14.5) <= x0 - 8, (q, o)
        for reg, dy, shape in ((ex["regions"], -4.5 if ex["aou"] else 0, "dot"), (ex["aou"], 4.5, "dia")):
            if reg is None: continue
            m, se = reg[o]["pooled"]; yy = y - 5 + dy; a_, b_ = m - 1.96 * se, m + 1.96 * se; assert lo <= a_ and b_ <= hi, (q, o, a_, b_)
            c.line(sx(a_), yy, sx(b_), yy, col, 1.7, cap="butt")
            if shape == "dot": c.dot(sx(m), yy, col, 3.3, sw=0)
            else: c.diamond(sx(m), yy, col, 4.0, hollow=True)
    lab = lambda t: f"{math.exp(t):g}"
    for t in ticks: c.text(sx(t), E1 + 2 * RP + 24, lab(t), 14.5, fill=C["ink2"], anchor="middle"); assert sx(t) + tw(lab(t), 14.5) / 2 <= cx + CWD, (q, t)
    c.text(sx(ticks[0]) - tw(lab(ticks[0]), 14.5) / 2 - 9, E1 + 2 * RP + 24, unit, 14.5, fill=C["ink2"], anchor="end")
L = math.log
column(CXS[0], "Drug discovery", "LPA variant → heart attack", "stronger with or without diabetes?", E["Drug discovery"],
       {"people with diabetes at baseline": "with diabetes", "people without diabetes at baseline": "without diabetes"}, (L(0.95), L(1.6), (L(1.0), L(1.5)), 0.0), "OR", lambda x, y_: c.dna(x, y_, 0.62))
column(CXS[1], "Trial design", "Angina → major CV events", "stronger under or over 60?", E["Trial design"],
       {"people aged 60 or older at baseline": "60 or older", "people younger than 60 at baseline": "under 60"}, (L(0.9), L(5.6), (L(1), L(2), L(4)), 0.0), "RR", lambda x, y_: c.qcard(x, y_ + 1, C["q"], 0.9))
column(CXS[2], "Diagnosis", "HDL → coronary heart disease", "stronger with or without obesity?", E["Diagnosis"],
       {"people with obesity (BMI of 30 or more)": "with obesity", "people without obesity (BMI below 30)": "without obesity"}, (L(0.68), L(1.04), (L(0.8), L(1.0)), 0.0), "HR", lambda x, y_: c.trend(x, y_, 0.62, C["q"]))
# ---------------------------------------------------------------- bottom strip, in plain words: in general, how often the five models are right on such questions
N = GEN["n"]; acc = GEN["acc"]; op = sorted(acc[n] for n in E["Diagnosis"]["open"]); fr = sorted(acc[n] for n in E["Diagnosis"]["frontier"]); fixed = GEN["fixed_none"]
assert abs(fixed - 100 * GEN["n_none"] / N) < 1e-9 and fixed > max(op) and fixed < min(fr)        # the reference is the commonest answer, 'no clear difference'
ya = 280; c.line(10, ya - 32, 990, ya - 32, C["grid"], 1.4)
assert 14 + tw(f"All {N} questions", TS, "bold") <= XE; c.text(14, ya - 7, f"All {N} questions", TS, "bold")
c.dot(18, ya + 9, C["j"], 4.0, sw=0); c.text(26, ya + 14, "open", 14.5, fill=C["ink2"]); xd = 26 + tw("open", 14.5) + 13
c.diamond(xd, ya + 9, C["j"], 4.6, hollow=True); c.text(xd + 9, ya + 14, "frontier", 14.5, fill=C["ink2"])
lo, hi = 0, 100; x0, x1 = CXS[0] + 6, 984; sx = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
c.line(x0, ya, x1, ya, C["line"], 1.6); c.line(x0, ya - 6, x0, ya + 6, C["n"], 2); c.line(x1, ya - 6, x1, ya + 6, C["n"], 2)
c.text(x0, ya - 12, "0%", 14.5, fill=C["ink2"]); c.text(x1, ya - 12, "100%", 14.5, fill=C["ink2"], anchor="end")
c.line(sx(fixed), ya - 8, sx(fixed), ya + 8, C["ink"], 2.2); fl = f"one fixed answer {fixed:.0f}%"; c.text(sx(fixed) - 8, ya + 16, fl, 14.5, fill=C["ink2"], anchor="end")
for v in op: c.dot(sx(v), ya, C["j"], 5.5, sw=1.5)
for v in fr: c.diamond(sx(v), ya, C["j"], 6.0, hollow=True)
allv = op + fr; lbl = f"5 LLMs answer {min(allv):.0f} to {max(allv):.0f}% correctly"; xl = sx(max(allv)) + 22
assert xl + tw(lbl, 14.5, "bold") + 16 <= x1 - tw("100%", 14.5), (xl, tw(lbl, 14.5, "bold"))
c.text(xl, ya - 12, lbl, 14.5, "bold", C["j"])
# ---------------------------------------------------------------- macros for the caption and the appendix
def ratio(e, o, coh): return f"{math.exp((e['regions'] if coh == 'Ukb' else e['aou'])[o]['pooled'][0]):.2f}"
MM = {}
for key, e, a, b in (("Lpa", E["Drug discovery"], "people with diabetes at baseline", "people without diabetes at baseline"), ("Mace", E["Trial design"], "people younger than 60 at baseline", "people aged 60 or older at baseline"),
                     ("Hdl", E["Diagnosis"], "people with obesity (BMI of 30 or more)", "people without obesity (BMI below 30)")):
    for coh in ("Ukb", "Aou"):
        if coh == "Aou" and e["aou"] is None: continue
        MM[f"mot{coh}{key}A"] = ratio(e, a, coh); MM[f"mot{coh}{key}B"] = ratio(e, b, coh)
assert "motAouLpaA" not in MM and "motAouMaceA" in MM and "motAouHdlA" in MM                      # the caption says: All of Us has the second and third contrast, not the first
MM["motCtxN"] = f"{N}"; MM["motCtxNoneN"] = f"{GEN['n_none']}"; MM["motCtxFixed"] = f"{fixed:.1f}"; MM["motCtxTrained"] = f"{GEN['trained_acc']:.1f}"
for n, k in (("Qwen2.5-7B", "Seven"), ("Qwen2.5-14B", "Fourteen"), ("Qwen3-14B", "Qthree"), ("Claude Sonnet 5.5", "Sonnet"), ("Claude Haiku 5.5", "Haiku")):
    MM["motCtxAcc" + k] = f"{acc[n]:.1f}"
    if n in GEN["picks_a_group_on_none"]: MM["motCtxNamesGroup" + k] = f"{GEN['picks_a_group_on_none'][n]:.1f}"
    else: MM["motCtxNamesGroup" + k] = f"{GEN['open_picks_a_group_on_none'][n]:.1f}"
# the frontier models by what the cohort shows (d45_frontier_subgroup_full.py, asked order): the lower-risk group stronger, the higher-risk group stronger
FS = json.load(open("/path/to/workspace/rwe_ukb_expansion_20261130/downstream/out/frontier_subgroup_full.json"))
for m, k in (("claude-sonnet-5-5", "Sonnet"), ("claude-haiku-5-5", "Haiku")):
    r = FS["arms"][m + " asked"]; assert abs(r["all"] - float(MM["motCtxAcc" + k])) < 0.06 and abs(100 - r["none"] - float(MM["motCtxNamesGroup" + k])) < 0.06, (m, r)   # the same answers as in context_examples.json
    MM[f"motCtx{k}Lower"] = f"{r['with']:.1f}"; MM[f"motCtx{k}Higher"] = f"{r['against']:.1f}"
MM["motCtxLowerN"] = f"{FS['n']['with']}"; MM["motCtxHigherN"] = f"{FS['n']['against']}"; assert FS["n"]["none"] == GEN["n_none"] and sum(FS["n"].values()) == N
MM["motCtxAccMin"] = f"{min(allv):.0f}"; MM["motCtxAccMax"] = f"{max(allv):.0f}"
for u, k in (("Drug discovery", "Drug"), ("Trial design", "Trial"), ("Diagnosis", "Diag")): MM["motPool" + k] = f"{J['pool'][u]}"
open(P + "/generated/numbers_motivation.tex", "w").write("".join(f"\\newcommand{{\\n{k}}}{{{v}}}\n" for k, v in sorted(MM.items())))
c.save(OUT + "/pt2_motivation", OUT + "/preview/pt2_motivation.png", 1.9, "pt2_motivation"); print("written", OUT + "/pt2_motivation.svg", MM)
