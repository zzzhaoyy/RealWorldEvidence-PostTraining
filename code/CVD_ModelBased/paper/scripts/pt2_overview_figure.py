#!/usr/bin/env python3
"""Overview figure of the post-training paper (Figure 2): gated cohorts -> effect table -> question designs -> student LLM -> closed-book tests on what was never seen.
Restyle of 2026-12-08: redrawn with the kit in pt2_figkit.py on a 1000-unit canvas, so that no text is below 6.6 pt at the width of the page (the first version was
drawn 1900 units wide and printed at 3.6-5.5 pt), with delta chips on the four headline tiles (green only where the 95% interval of the gain excludes zero).
Every number comes from generated/pt2_fmt.json / pt2.json (pt2_numbers.py) or from the aggregate example file of aou_v5x/a31_paper_example.py; the condensed
question text is checked against that file. Output: <paper dir>/figures/pt2_overview.{svg,pdf} + figures/preview/pt2_overview.png.
Usage: python pt2_overview_figure.py <paper dir>"""
import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pt2_figkit import Cv, C, tw, kind_of, EM_S, EM_G
P = sys.argv[1].rstrip("/"); OUT = P + "/figures"; F = json.load(open(P + "/generated/pt2_fmt.json")); N = json.load(open(P + "/generated/pt2.json"))
X = json.load(open("/path/to/workspace/rwe_ukb_expansion_20261130/aou_v5x/out_v2/paper_example.json"))
# 2026-12-10 (project rule: a displayed question must visibly carry its clinical meaning): the example is chosen for clinical interest (a31_paper_example.py), and its
# first line is the clinical question in bold. The condensed text below says exactly what the asserts check.
assert X["family"] == "TP2" and X["kind"] == "biomarker" and X["diagnosis"] == "cirrhosis" and X["scale"] == "pp" and X["gold"] == max(X["estimate"], key=lambda o: abs(X["estimate"][o]))
assert X["answers"]["base"] != X["gold"] and X["answers"]["aou2_joint_s0"] == X["gold"]
# Plain restyle (2026-12-10, request: white background, no boxes or zone fills, few icons, little text; title 'From Priors to Evidence'): four columns read left to right,
# patient records -> evidence as questions -> post-training -> results drawn as before -> after, each row with its own reference (chance or entity-blind rule).
import re
R = dict(re.findall(r"\\newcommand\{\\nrv(\w+)\}\{(.*)\}", open(P + "/generated/numbers_rev.tex").read()))
def rv(k): v = R[k]; assert v != "??", k; return float(v.replace("$-$", "-").replace(",", ""))
# Layout (2026-12-11, request: larger text, centred, less white space): body text 17.5 units (8 pt at page width, was 14.5 = 6.6 pt),
# headers 19; every column is as wide as its content and everything in it is centred on the column's axis (header, lists as centred blocks, notes); the columns
# still share one grid of eight text lines (first line and last line common to all), now 32 units apart. The tiny interval marks of the example were dropped
# (numbers stay); the cohort-transfer row and the references of column 4 are unchanged.
B, HS = 17.5, 19
L = [72 + 32 * k for k in range(8)]; MID = lambda y: y - 6          # baselines; MID: vertical centre of a text line of size B
c = Cv(1000, 306)
est = X["estimate"]; order = sorted(est, key=lambda o: -abs(est[o]))[:4]; short = {"systolic blood pressure": "systolic BP"}; val = lambda o: f"{est[o]:+.1f}".replace("-", "−")
rows = [("transfer", "UKB, unseen entities", N["fcBaseSevenUkbX"], N["fcSftSevenUkbX"], F["fcSftSevenUkbX"], 50.0),
        ("transfer", "All of Us, unseen entities", N["aouBasePick"], N["aouAouPick"], F["aouAouPick"], N["aouRefPickBest"]),
        ("transfer", "UKB, never trained on", N["cohBaseUkbW"], N["cohMimicaouUkbW"], F["cohMimicaouUkbW"], 50.0),
        ("prior", "groups of people", rv("EmBaseSevenFc"), rv("EmEmFc"), R["EmEmFc"], rv("EmBlindRule")),
        ("prior", "a wrong prior, own data", rv("XvTwoPwInRef"), rv("XvTwoPwInTrue"), R["XvTwoPwInTrue"], 50.0)]
TIT = ("Patient records", "Evidence as questions", "Post-training", "From prior to evidence"); COL = (C["g"], C["q"], C["a"], C["e"])
QT, QS, NOTE2 = f"An early sign of {X['diagnosis']}?", "1 to 2 years prior, vs matched", "kept if H1 and H2 agree"
TAGW = max(tw(short.get(o, o), B, "bold") for o in order) + 22; VALW = max(tw(val(o), B, "bold") for o in order); OPTW = TAGW + 16 + VALW
LABW = max(tw(r[1], B) for r in rows); AXW = 96; NUMW = max(tw(r[4], B, "bold") for r in rows); ROWW = LABW + 12 + AXW + 10 + NUMW
hw = lambda t: 22 + 7 + tw(t, HS, "bold")                           # numbered disc + header text
W = [max(hw(TIT[0]), 30 + 10 + tw("UK Biobank", B), tw("records stay inside", B), tw("estimate ± SE leaves", B, "bold")),
     max(hw(TIT[1]), tw(QT, B, "bold"), tw(QS, B, style="italic"), OPTW, 22 + tw(NOTE2, B)),
     max(hw(TIT[2]), 80 * 1.4, tw("entities only", B)),
     max(hw(TIT[3]), ROWW)]
GAP = (c.w - 8 - sum(W)) / 3; assert GAP >= 30, (W, GAP)             # room for an arrow between two columns
X0s = [4 + sum(W[:k]) + GAP * k for k in range(4)]; CEN = [X0s[k] + W[k] / 2 for k in range(4)]
for k in range(4):
    x = CEN[k] - hw(TIT[k]) / 2; c.add(f'<circle cx="{x + 11:.1f}" cy="18" r="11" fill="{COL[k]}"/>'); c.text(x + 11, 23.2, str(k + 1), 14.5, "bold", "#fff", "middle"); c.text(x + 29, 24.5, TIT[k], HS, "bold")
    c.line(X0s[k], 40, X0s[k] + W[k], 40, COL[k], 1.4); c.add(f'<line x1="{CEN[k] - 26:.1f}" y1="40" x2="{CEN[k] + 26:.1f}" y2="40" stroke="{COL[k]}" stroke-width="3.2" stroke-linecap="round"/>')
AY = (L[0] - 22 + L[7] + 5) / 2                                     # middle of the band from the top of the first line to the bottom of the last
for k, col in ((0, C["q"]), (1, C["a"]), (2, C["e"])):
    xa = X0s[k] + W[k] + (GAP - 22) / 2; c.arrow(xa, AY, xa + 22, AY, col, 3.4, head=10)
ctext = lambda k, y, t, size=B, weight="normal", fill=None, style="normal": c.text(CEN[k], y, t, size, weight, fill, "middle", style)
# ---- 1. patient records: three cohorts, each centred on a pair of lines, as one centred block; the note on the last two lines
bw = 30 + 10 + max(tw(n, B) for n in ("UK Biobank", "MIMIC-IV", "All of Us")); bx = CEN[0] - bw / 2
for i, nm in enumerate(("UK Biobank", "MIMIC-IV", "All of Us")):
    yc = (MID(L[2 * i]) + MID(L[2 * i + 1])) / 2; c.cylinder(bx, yc - 18, 30, 36, C["d"], C["df"], 1.9); c.lock(bx + 15, yc + 6, C["d"], 0.42); c.text(bx + 40, yc + 6, nm, B)
ctext(0, L[6], "records stay inside", fill=C["ink2"]); ctext(0, L[7], "estimate ± SE leaves", weight="bold", fill=C["g"])
# ---- 2. evidence as a question: the clinical question on the first two lines, four options as a centred block on lines 3-6, the note on the last line
ctext(1, L[0], QT, weight="bold"); ctext(1, L[1], QS, style="italic")
ox = CEN[1] - OPTW / 2
for i, o in enumerate(order):
    y = L[2 + i]; yc = MID(y); g = o == X["gold"]
    if g:
        w = tw(short.get(o, o), B, "bold") + 22; c.rrect(ox, yc - 13, w, 26, 13, C["g"]); c.text(ox + 11, y, short.get(o, o), B, "bold", "#fff")
    else: c.text(ox + 11, y, short.get(o, o), B)
    c.text(ox + OPTW, y, val(o), B, "bold" if g else "normal", C["g"] if g else C["ink"], "end")
nx = CEN[1] - (22 + tw(NOTE2, B)) / 2; c.mark(nx + 8, MID(L[7]), True, 8.5); c.text(nx + 22, L[7], NOTE2, B, fill=C["ink2"])
# ---- 3. post-training: the model icon above the SFT tag, the note on the last two lines
RS = 1.4; top, bot = L[0] - 20, MID(L[5]) - 15 - 8; c.robot(CEN[2] - 40 * RS, top + (bot - top - 88 * RS) / 2, C["a"], EM_S, RS)   # icon 80 x 88 at scale 1
w = tw("evidence", 18.5, "bold") + 30; c.rrect(CEN[2] - w / 2, MID(L[5]) - 15, w, 30, 15, C["a"]); c.text(CEN[2], MID(L[5]) + 6.5, "evidence", 18.5, "bold", "#fff", "middle")   # 2026-12-17: evidence post-training (was the tag SFT)
ctext(2, L[6], "from training", fill=C["ink2"]); ctext(2, L[7], "entities only", fill=C["ink2"])
# ---- 4. from prior to evidence: group title (centred), three rows, group title, two rows, legend (centred) = the eight lines
rx = CEN[3] - ROWW / 2; ax0 = rx + LABW + 12; ax1 = ax0 + AXW; XV = lambda v: ax0 + (v - 20) / 80 * (ax1 - ax0)   # axis 20-100: every value and reference in these rows is above 20
k = 0; last = None
for grp, lab, a, b, fb, ref in rows:
    col = C["a"] if grp == "transfer" else C["e"]
    if grp != last:
        t = "Transfer" if grp == "transfer" else "Correcting the prior"; yc = MID(L[k]); gx = CEN[3] - (26 + tw(t, B, "bold")) / 2
        if grp == "transfer": c.globe(gx + 9, yc, col, 0.68)
        else: c.add(f'<circle cx="{gx + 9:.1f}" cy="{yc}" r="9.5" fill="{col}"/><path d="M{gx + 4.5:.1f} {yc} L{gx + 8:.1f} {yc + 3.5} L{gx + 14:.1f} {yc - 3.5}" stroke="#fff" stroke-width="2.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>')
        c.text(gx + 26, L[k], t, B, "bold", col); k += 1; last = grp
    y = L[k]; yc = MID(y); c.text(rx, y, lab, B)
    c.line(ax0, yc, ax1, yc, C["grid"], 1.2); c.line(XV(ref), yc - 10, XV(ref), yc + 10, C["ink"], 2.4)
    c.arrow(XV(a) + 6, yc, XV(b) - 7, yc, col, 2.8, head=7); c.dot(XV(a), yc, C["mute"], 5.8, hollow=True); c.dot(XV(b), yc, col, 6.6)
    c.text(rx + ROWW, y, fb, B, "bold", col, "end"); k += 1
assert k == 7, k
yl = L[7]; yc = MID(yl); parts = (("before", 20), ("after", 20), ("chance or rule", 14)); lw = sum(tw(t, B) + g for t, g in parts) + 2 * 18; x = CEN[3] - lw / 2
c.dot(x + 7, yc, C["mute"], 5.8, hollow=True); x += 20 + c.text(x + 20, yl, "before", B, fill=C["ink2"]) + 18
c.dot(x + 7, yc, C["a"], 6.4); x += 20 + c.text(x + 20, yl, "after", B, fill=C["ink2"]) + 18
c.line(x + 3, yc - 9, x + 3, yc + 9, C["ink"], 2.4); c.text(x + 14, yl, "chance or rule", B, fill=C["ink2"])
c.save(OUT + "/pt2_overview", OUT + "/preview/pt2_overview.png", 1.9, "pt2_overview"); print("written", OUT + "/pt2_overview.svg")
