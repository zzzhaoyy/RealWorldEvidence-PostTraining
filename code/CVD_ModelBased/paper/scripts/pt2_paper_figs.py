#!/usr/bin/env python3
"""Paper versions (restyle of 2026-12-08) of the chart figures of the post-training paper: variety (Figure 4), rl, gains, match, pipeline, examples.
Drawn with pt2_figkit.py from generated/pt2.json and generated/pt2_fmt.json only (no number typed by hand). pt2_figures.py calls draw_all() for the paper output and
keeps its own older drawings for the project site. Colour rule of every signed difference: green with an up arrow / red with a down arrow only when the 95% interval
in pt2.json excludes zero; grey when it includes zero; plain bold when no interval was computed. Every panel shows its reference (chance, entity-blind rule).
Usage: python pt2_paper_figs.py <paper dir>   (or through pt2_figures.py)"""
import json, sys, os, math, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pt2_figkit import Cv, C, tw, num, kind_of, EM_S, EM_Q, EM_G
FAMCOL = [C["a"], C["e"], C["q"], C["t"], C["d"], "#C0527A", "#8A9A2B"]
def K(N, k): return kind_of(N[k], N.get(k + "Lo"), N.get(k + "Hi"))
def yaxis(c, x0, x1, y0, y1, lo, hi, ticks, size=14.5):
    Y = lambda v: y1 - (v - lo) / (hi - lo) * (y1 - y0)
    for t in ticks: c.line(x0, Y(t), x1, Y(t), C["grid"], 1.1); c.text(x0 - 8, Y(t) + 5, f"{t:g}", size, fill=C["ink2"], anchor="end")
    return Y
def refline(c, x0, x1, y, label, col, dash, side="end", dy=-6, size=14.5, weight="normal"):
    c.line(x0, y, x1, y, col, 1.6, dash); c.text(x1 - 4 if side == "end" else x0 + 4, y + dy, label, size, weight, col, side if side == "end" else "start")

# ------------------------------------------------------------------ Figure 4: variety against volume
def variety(N, F, only_a=False):
    c = Cv(500 if only_a else 1000, 400); lo, hi = 60, 90; ticks = (60, 70, 80, 90); yt, yb = 96, 286
    def frame(x, title, sub):
        c.card(x, 8, 484, 384, 14, C["panel"], C["edge"]); c.head(x + 14, 20, 456, title, C["a"], 16.5, sub)
    def refs(x0, x1, Y, side):
        refline(c, x0, x1, Y(N["divbase"]), f"untrained {F['divbase']}", C["n"], "6 4", side, weight="bold"); refline(c, x0, x1, Y(N["divRuleAll"]), f"target rule {F['divRuleAll']}", C["ink2"], "2 4", side)
    # (a) number of families at a fixed budget
    frame(8, ("" if only_a else "a  ") + "Same budget, more families", f"{F['countVarietyN']} questions each"); x0, x1 = 64, 474; Y = yaxis(c, x0, x1, yt, yb, lo, hi, ticks); refs(x0, x1, Y, "end")
    xs = {1: x0 + 62, 2: x0 + 162, 3: x0 + 262, 7: x0 + 362}
    arms = {1: ["OneCD", "OneCB", "OneBC"], 2: ["TwoCDCB", "TwoCDBC", "TwoCBBC"], 3: ["Threedis"], 7: ["Sevenall"]}; means = {1: N["divOneFamilyMean"], 2: N["divTwoFamilyMean"], 3: N["divThreedis"], 7: N["divSevenall"]}
    c.poly([(xs[k], Y(means[k])) for k in (1, 2, 3, 7)], C["a"], 3.4)
    for k, v in arms.items():
        if len(v) > 1:
            for j, a in enumerate(v): c.dot(xs[k] - 34 + j * 11, Y(N["div" + a]), C["mute"], 4.4, sw=1.4)
        else: c.line(xs[k], Y(N["div" + v[0] + "Min"]), xs[k], Y(N["div" + v[0] + "Max"]), C["a"], 2.2)
        c.dot(xs[k], Y(means[k]), C["a"], 7.5); c.text(xs[k] + (12 if k < 3 else 0), Y(means[k]) + (22 if k < 3 else -14), num(means[k]), 17, "bold", anchor="start" if k < 3 else "middle")
        c.stack(xs[k], yb + 22, k, FAMCOL, 1.0); c.text(xs[k], yb + 52, f"{k} famil" + ("y" if k == 1 else "ies"), 14.5, fill=C["ink2"], anchor="middle")
    c.text(xs[1] - 2, Y(N["divOneBC"]) + 5, "B2C only", 14.5, fill=C["ink2"])
    d = means[7] - means[1]; xm = (xs[1] + xs[7]) / 2; c.line(xs[1], 84, xs[7], 84, C["ink2"], 1.5); c.line(xs[1], 84, xs[1], 90, C["ink2"], 1.5); c.line(xs[7], 84, xs[7], 90, C["ink2"], 1.5)
    c.delta(xm, 75, f"{num(d, 1, True)} points, 1 to 7 families", "plain", 15, "middle", bare=True)
    c.dot(x0 + 6, yb + 82, C["a"], 6); c.text(x0 + 18, yb + 87, "mean", 14.5, fill=C["ink2"]); c.dot(x0 + 76, yb + 82, C["mute"], 4.4, sw=1.4); c.text(x0 + 86, yb + 87, "one composition (3 runs)", 14.5, fill=C["ink2"])
    c.line(x0 + 268, yb + 75, x0 + 268, yb + 89, C["a"], 2.2); c.text(x0 + 276, yb + 87, "range of runs", 14.5, fill=C["ink2"])
    if only_a: return c                                              # one-column version for the main text (panel a alone)
    # (b) number of questions, one family against seven
    frame(508, "b  More of one family, no gain", "volume, log scale"); x0, x1 = 564, 974; Y = yaxis(c, x0, x1, yt, yb, lo, hi, ticks); refs(x0, x1, Y, "start")
    X = lambda n: x0 + 30 + (math.log(n) - math.log(400)) / (math.log(5600) - math.log(400)) * (x1 - x0 - 92)
    for n in (500, 1000, 2000, 5000): c.line(X(n), yb, X(n), yb + 5, C["line"], 1.2); c.text(X(n), yb + 22, f"{n:,}", 14.5, fill=C["ink2"], anchor="middle")
    c.text((x0 + x1) / 2 - 15, yb + 46, "training questions", 14.5, fill=C["ink2"], anchor="middle")
    ser = (("seven families", C["a"], 7, [("countDivNsmallN", "divNsmall"), ("countDivNmidN", "divNmid"), ("countVarietyN", "divSevenall"), ("countDivNlargeN", "divNlarge")]),
           ("C2D only", C["e"], 1, [("countVarietyN", "divOneCD"), ("countDivOneCDbigN", "divOneCDbig")]), ("B2C only", C["q"], 1, [("countVarietyN", "divOneBC"), ("countDivOneBCbigN", "divOneBCbig")]))
    for nm, col, nf, pts in ser:
        c.poly([(X(N[a]), Y(N[b])) for a, b in pts], col, 3.4)
        for a, b in pts:
            if b + "Min" in N: c.line(X(N[a]), Y(N[b + "Min"]), X(N[a]), Y(N[b + "Max"]), col, 2.2)
            c.dot(X(N[a]), Y(N[b]), col, 7)
        a, b = pts[-1]; a0, b0 = pts[0]
        if nf == 7: c.text(X(N[a]), Y(N[b]) - 14, num(N[b]), 17, "bold", anchor="middle"); c.text(X(N[a0]), Y(N[b0]) + 26, num(N[b0]), 17, "bold", anchor="middle")
        else:
            c.text(X(N[a]) + 13, Y(N[b]) + 6, num(N[b]), 17, "bold"); dd = N[b] - N[b0]
            c.text(X(N[a0]) - 12, Y(N[b0]) + 6, num(N[b0]), 15, fill=C["ink2"], anchor="end")
    lx = 526
    for nm, col, nf, pts in ser:
        c.stack(lx + (10 if nf == 1 else 20), yb + 81, nf, FAMCOL if nf == 7 else [col], 0.78); lx += 26 if nf == 1 else 46; c.line(lx, yb + 82, lx + 18, yb + 82, col, 3.4); lx += 24; lx += c.text(lx, yb + 87, nm, 14.5, fill=C["ink2"]) + 16
    return c

# ------------------------------------------------------------------ RL after SFT (one column)
def rl(N, F):
    c = Cv(480, 372); c.card(6, 6, 468, 360, 14, C["panel"], C["edge"]); c.head(18, 17, 444, "RL add-on", C["a"], 16.5, "ordering accuracy, one mark per run")
    lo, hi = 81, 93; x0, x1, yt, yb = 50, 462, 92, 250; Y = yaxis(c, x0, x1, yt, yb, lo, hi, (82, 84, 86, 88, 90, 92))
    grp = (("TestW", "test", "2 targets"), ("TestX", "test", "2 entities"), ("ValW", "validation", "2 targets"), ("ValX", "validation", "2 entities"))
    for i, (g, a, b) in enumerate(grp):
        cx = x0 + 52 + i * 103; k = "rlTop" + g
        if i: c.line(cx - 52, yt - 6, cx - 52, yb + 44, C["edge"], 1.2, "3 4")
        c.dot(cx - 34, Y(N[k + "Start"]), C["mute"], 6, hollow=True)
        for j, s_ in enumerate("abc"): c.dot(cx - 16 + (j - 1) * 6.5, Y(N[f"{k}Sup{s_}"]), C["a"], 4.6, sw=1.3)
        for j, s_ in enumerate("abc"): c.dot(cx + 12 + (j - 1) * 6.5, Y(N[f"{k}Rl{s_}"]), C["e"], 4.6, sw=1.3)
        c.diamond(cx + 38, Y(N[k + "Perm"]), C["q"], 6, hollow=True)
        top = Y(max(N[k + "RlMax"], N[k + "SupMax"])) - 14; c.delta(cx, top, F[k + "Diff"].replace("-", "−"), K(N, k + "Diff"), 15, "middle")
        c.text(cx, yb + 22, a, 15, "bold", anchor="middle"); c.text(cx, yb + 40, b, 14.5, fill=C["ink2"], anchor="middle")
    c.text(x0 + 4, yb - 5, "axis cut · chance 50", 14.5, fill=C["ink2"])
    y = 322; x = 22
    for kind, col, lab in (("hollow", C["mute"], "start"), ("dot", C["a"], "supervised"), ("dot", C["e"], "RL"), ("dia", C["q"], "RL, permuted reward")):
        (c.diamond(x + 7, y - 5, col, 6, hollow=True) if kind == "dia" else c.dot(x + 7, y - 5, col, 5.5 if kind == "hollow" else 5, hollow=kind == "hollow", sw=2 if kind == "hollow" else 1.3)); x += 18; x += c.text(x, y, lab, 14.5, fill=C["ink2"]) + 14
    c.delta(22, 350, "+x", "up", 14.5); c.text(22 + 46, 350, "RL − supervised, interval excludes 0", 14.5, fill=C["ink2"]); c.delta(332, 350, "+x", "flat", 14.5); c.text(332 + 34, 350, "includes 0", 14.5, fill=C["ink2"])
    return c

# ------------------------------------------------------------------ every design: untrained -> all-designs model, with its entity-blind reference (one column)
def gains(N, F):
    rows = [("cmp", "UKB · 2 targets", "fcBaseSevenUkbW", "fcAlldUkbW", N["fcRuleUkbW"], "fcGainAlldUkbW"), ("cmp", "UKB · 2 entities", "fcBaseSevenUkbX", "fcAlldUkbX", 50.0, "fcGainAlldUkbX"),
            ("cmp", "MIMIC · 2 targets", "fcBaseSevenMimW", "fcAlldMimW", N["fcRuleMimW"], "fcGainAlldMimW"), ("cmp", "MIMIC · 2 entities", "fcBaseSevenMimX", "fcAlldMimX", 50.0, "fcGainAlldMimX"),
            ("oth", "Single effect", "effBase", "effAlld", N["effRefTarget"], "effGainAlld"), ("oth", "Number", "numBase", "numAlld", N["numRef"], "numGainAlld"), ("oth", "Top-3 list", "listBase", "listAlld", N["listRef"], "listGainAlld"),
            ("oth", "From two numbers", "drvBaseW", "drvAlldW", N["drvRefW"], "drvGainAlldW"), ("oth", "Multi-fact", "matchDirectBase", "matchDirectAlld", N["matchChance"], "matchGainDirectAlld")]
    rh = 31; c = Cv(480, 116 + rh * len(rows) + 62); c.card(6, 6, 468, c.h - 12, 14, C["panel"], C["edge"]); c.head(18, 17, 444, "One model, every design", C["a"], 16.5, "unseen entities")
    xl, xr = 178, 388; X = lambda v: xl + (v - 20) / 80 * (xr - xl); top = 92; yb = top + rh * len(rows) + 12
    for t in (20, 40, 60, 80, 100): c.line(X(t), top - 8, X(t), yb - 6, C["grid"], 1.1); c.text(X(t), yb + 12, str(t), 14.5, fill=C["ink2"], anchor="middle")
    y = top
    for i, (kind, lab, a, b, ref, gk) in enumerate(rows):
        if i == 0: c.text(20, y - 14, "Comparisons, forced choice", 14.5, "bold", C["d"])
        if i == 4: y += 22; c.text(20, y - 14, "Other designs, score 0 to 100", 14.5, "bold", C["d"])
        yy = y + 8; va, vb = N[a], N[b]
        c.text(20, yy + 5, lab, 14.5, maxw=124)
        c.line(X(ref), yy - 10, X(ref), yy + 10, C["ink"], 3)
        if abs(X(vb) - X(va)) > 14:
            c.arrow(X(va) + (6 if vb > va else -6), yy, X(vb) - (7 if vb > va else -7), yy, C["a"], 3, head=8)
        c.dot(X(va), yy, C["mute"], 5.5, hollow=True); c.dot(X(vb), yy, C["a"], 6.2)
        c.delta(398, yy + 5, F[gk].replace("-", "−"), K(N, gk), 14.5); y += rh
    yl = yb + 34; c.dot(26, yl - 5, C["mute"], 5.5, hollow=True); c.text(38, yl, "untrained", 14.5, fill=C["ink2"]); c.dot(118, yl - 5, C["a"], 6); c.text(130, yl, "all designs", 14.5, fill=C["ink2"])
    c.line(222, yl - 13, 222, yl + 3, C["ink"], 3); c.text(231, yl, "entity-blind reference", 14.5, fill=C["ink2"])
    c.delta(20, yl + 22, "+x", "up", 14.5); c.text(66, yl + 22, "interval excludes 0", 14.5, fill=C["ink2"]); c.delta(214, yl + 22, "+x", "plain", 14.5); c.text(248, yl + 22, "no interval computed", 14.5, fill=C["ink2"])
    return c

# ------------------------------------------------------------------ multi-fact questions by number of candidates (one column)
def match(N, F):
    c = Cv(480, 352); c.card(6, 6, 468, 340, 14, C["panel"], C["edge"]); c.head(18, 17, 444, "Multi-fact questions", C["a"], 16.5, "harder with more candidates")
    x0, x1, yt, yb = 50, 398, 66, 248; Y = yaxis(c, x0, x1, yt, yb, 0, 100, (0, 20, 40, 60, 80, 100)); xs = {"Two": x0 + 60, "Three": x0 + 148, "Four": x0 + 236, "Six": x0 + 324}
    ch = [(xs[m], Y(N[f"matchM{m}Chance"])) for m in xs]
    c.add('<polygon points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in ch + [(xs["Six"], Y(0)), (xs["Two"], Y(0))]) + f'" fill="{C["nf"]}"/>'); c.poly(ch, C["n"], 1.8, "6 4")
    ser = (("combine own facts", "Ceiling", C["q"]), ("check, then answer", "Check", C["e"]), ("direct answer", "Direct", C["a"]))
    for nm, k, col in ser: c.poly([(xs[m], Y(N[f"matchM{m}{k}"])) for m in xs], col, 3.4)
    for nm, k, col in ser:
        for m in xs: c.dot(xs[m], Y(N[f"matchM{m}{k}"]), col, 6.5)
        c.text(xs["Six"] + 13, Y(N[f"matchMSix{k}"]) + 6, F[f"matchMSix{k}"], 16.5, "bold"); c.text(xs["Two"] - 12, Y(N[f"matchMTwo{k}"]) + 6, F[f"matchMTwo{k}"], 15, fill=C["ink2"], anchor="end")
    c.text(xs["Six"] + 13, Y(N["matchMSixChance"]) + 6, F["matchMSixChance"], 15, fill=C["n"]); c.text(xs["Three"], Y(8), "chance", 14.5, "bold", C["n"], "middle")
    for m, n in zip(xs, (2, 3, 4, 6)): c.text(xs[m], yb + 20, str(n), 14.5, fill=C["ink2"], anchor="middle")
    c.text((x0 + x1) / 2, yb + 40, "candidate conditions", 14.5, fill=C["ink2"], anchor="middle")
    x = 20; y = 314
    for nm, k, col in ser[::-1]: c.line(x, y - 5, x + 18, y - 5, col, 3.4); c.dot(x + 9, y - 5, col, 5); x += 24; x += c.text(x, y, nm, 14.5, fill=C["ink2"]) + 10
    return c

# ------------------------------------------------------------------ pipeline (full width, appendix)
def pipeline(N, F):
    """plain style (2026-12-10, request: white background, no boxes or zone fills, few icons, little text)"""
    c = Cv(1000, 324)
    def title(x, t): c.text(x, 22, t, 16, "bold")
    def arrow(x): c.arrow(x, 112, x + 22, 112, C["line"], 2.4, head=8)
    title(10, "UK Biobank"); c.cylinder(12, 40, 30, 38, C["d"], C["df"], 1.8); c.text(52, 66, f"{F['countUkbN']} people", 14.5, fill=C["ink2"])
    for i, (a_, b_, k) in enumerate((("D", "discovery", "countRegionDN"), ("H1", "held out", "countRegionHoneN"), ("H2", "held out", "countRegionHtwoN"))):
        y = 108 + i * 24; c.text(12, y, a_, 15, "bold", C["a"] if i == 0 else C["g"]); c.text(44, y, b_, 14.5, fill=C["ink2"]); c.text(188, y, F[k], 14.5, anchor="end")
    c.text(12, 196, "records stay inside,", 14.5, fill=C["ink2"]); c.text(12, 214, "estimates leave", 14.5, fill=C["ink2"])
    arrow(200)
    title(236, "Effect table"); c.lines(236, 52, ["one cell = one effect", "entity → target", "estimate ± SE in D, H1, H2"], 14.5, 20, maxw=200)
    c.text(236, 136, "answer key", 15, "bold")
    for i, (ok, t) in enumerate(((True, "kept if H1, H2 agree"), (None, "'none' if near zero"), (False, "dropped if unclear"))):
        y = 160 + i * 24
        if ok is None: c.add(f'<circle cx="244" cy="{y - 5}" r="8" fill="{C["n"]}"/><rect x="239.5" y="{y - 6.3}" width="9" height="2.6" rx="1.3" fill="#fff"/>')
        else: c.mark(244, y - 5, ok, 8)
        c.text(258, y, t, 14.5, maxw=180)
    arrow(446)
    title(482, "Question designs")
    for i, (a_, b_) in enumerate((("comparison", "A, B, or C?"), ("single effect", "up or down?"), ("number", "the ratio?"), ("list", "top 3 of 10"), ("multi-fact", "which fits all?"))):
        y = 56 + i * 26; c.text(482, y, a_, 14.5, "bold"); c.text(690, y, b_, 14.5, fill=C["ink2"], anchor="end")
    arrow(704)
    title(740, "Evidence post-training")
    sx = 740 + c.text(740, 56, "supervised", 15, "bold", C["a"]) + 12; c.text(sx, 56, "4 designs, mixed", 14.5, fill=C["ink2"])   # 2026-12-17: stage names of evidence post-training
    c.text(740, 82, "RL", 15, "bold", C["a"]); c.text(sx, 82, "add-on, graded reward", 14.5, fill=C["ink2"])
    c.text(740, 120, "entities, split once", 14.5, fill=C["ink2"])
    c.text(740, 144, f"{int(N['countEntTrainN'])} train · {int(N['countEntValN'])} val. · {int(N['countEntTestN'])} test", 14.5)
    c.line(10, 240, 990, 240, C["grid"], 1.2)
    c.text(10, 266, "Closed-book test", 16, "bold"); c.text(10 + tw("Closed-book test", 16, "bold") + 10, 266, "no data, tools or passages", 14.5, fill=C["ink2"])
    for i, (a_, b_) in enumerate((("unseen entities", "conditions, drugs, variants"), ("second cohort", "MIMIC-IV hospital records"), ("unseen forms", "two-number, multi-fact"), ("references", "chance, entity-blind rules"))):
        x = 10 + i * 248; c.text(x, 294, a_, 14.5, "bold"); c.text(x, 314, b_, 14.5, fill=C["ink2"], maxw=238)
    return c

# ------------------------------------------------------------------ worked examples (full width, appendix)
def fnum(t):
    try: return float(str(t).replace("+", "").replace("−", "-"))
    except ValueError: return None
def examples(N, F, EX2):
    rows = [e for e in EX2["comparison"] if e.get("truth_num")][:4]; c = Cv(1000, 436)
    TT = {("C2D", "within"): "After {s}, rate ratio of new diagnoses", ("C2B", "cross"): "{s}, difference by condition history (SD)", ("B2C", "within"): "Predicting {s}, hazard ratio per SD", ("R2B", "within"): "Starting {s}, change in SD"}
    for i, e in enumerate(rows):
        px = 6 + (i % 2) * 498; py = 6 + (i // 2) * 198; c.card(px, py, 490, 190, 14, C["panel"], C["edge"])
        xl, xr = px + 214, px + 470; ratio = e["scale"] == "ratio"; null = 1.0 if ratio else 0.0; g = "ABC".index(e["gold"])
        title = TT.get((e["family"], e["form"]), "{s}").format(s=e["subject_en"]); title = title[:1].upper() + title[1:]; c.text(px + 16, py + 28, title, 16, "bold", maxw=458)
        x = px + 16 + c.text(px + 16, py + 52, "letter answer, untrained", 14.5, fill=C["ink2"]) + 12; c.mark(x, py + 47, e["before"] == e["gold"], 8)
        x += 14 + c.text(x + 14, py + 52, "trained", 14.5, fill=C["ink2"]) + 12; c.mark(x, py + 47, e["after"] == e["gold"], 8)
        tv = e["truth_num"]; bv = [fnum(v) for v in e["number_before"]]; av = [fnum(v) for v in e["number_after"]]; vals = [v for v in tv + bv + av if v is not None] + [null]
        if ratio:
            lo, hi = min(vals) / 1.16, max(vals) * 1.16; X = lambda v: xl + (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) * (xr - xl); ticks = [t for t in (0.25, 0.33, 0.5, 0.67, 1, 1.5, 2, 3, 4, 6, 8, 12) if lo <= t <= hi]; fmt = lambda v: f"{v:.2f}"; tf = lambda t: f"{t:g}"
        else:
            lo, hi = min(vals) - 0.05, max(vals) + 0.05; X = lambda v: xl + (v - lo) / (hi - lo) * (xr - xl); st = 0.1 if hi - lo <= 0.62 else 0.2; ticks = [round(k * st, 2) for k in range(int(math.floor(lo / st)), int(math.ceil(hi / st)) + 1) if lo <= k * st <= hi]; fmt = lambda v: f"{v:+.2f}".replace("-", "−"); tf = lambda t: ("0" if t == 0 else f"{t:+g}").replace("-", "−")
        last = -1e9
        for t in ticks:
            c.line(X(t), py + 70, X(t), py + 158, C["grid"], 1.1)
            if X(t) - last >= 34: c.text(X(t), py + 176, tf(t), 14.5, fill=C["ink2"], anchor="middle"); last = X(t)
        c.line(X(null), py + 70, X(null), py + 158, C["line"], 1.5, "4 4")
        for r in range(2):
            y = py + 100 + r * 40; nm_ = e["options_en"][r]; gold = r == g
            c.text(px + 200, y + 3, nm_, 14.5, "bold" if gold else "normal", C["g"] if gold else C["ink"], anchor="end", maxw=184)
            if bv[r] is not None and av[r] is not None and abs(X(av[r]) - X(bv[r])) > 14: c.arrow(X(bv[r]) + (6 if av[r] > bv[r] else -6), y, X(av[r]) - (7 if av[r] > bv[r] else -7), y, C["a"], 2.8, head=8)
            c.line(X(tv[r]), y - 13, X(tv[r]), y + 13, C["ink"], 3.4); lab = fmt(tv[r]); xx = min(max(X(tv[r]), xl + tw(lab, 14.5, "bold") / 2), xr - tw(lab, 14.5, "bold") / 2 + 14); c.text(xx, y - 18, lab, 14.5, "bold", anchor="middle")
            if bv[r] is not None: c.dot(X(bv[r]), y, C["mute"], 5.5, hollow=True)
            if av[r] is not None: c.dot(X(av[r]), y, C["a"], 6.2)
    y = 421; x = 14
    c.line(x + 6, y - 14, x + 6, y + 4, C["ink"], 3.4); x += 16; x += c.text(x, y, "cohort estimate", 14.5, fill=C["ink2"]) + 18; c.dot(x + 6, y - 5, C["mute"], 5.5, hollow=True); x += 18; x += c.text(x, y, "untrained model's number", 14.5, fill=C["ink2"]) + 18
    c.dot(x + 6, y - 5, C["a"], 6.2); x += 18; x += c.text(x, y, "trained model's number", 14.5, fill=C["ink2"]) + 18; x += c.text(x, y, "green", 14.5, "bold", C["g"]) + 6; x += c.text(x, y, "stronger effect = answer", 14.5, fill=C["ink2"]) + 18
    c.line(x + 4, y - 14, x + 4, y + 4, C["line"], 1.5, "4 4"); c.text(x + 14, y, "no effect", 14.5, fill=C["ink2"])
    return c

FIGS = dict(variety=variety, variety_a=lambda N, F: variety(N, F, True), rl=rl, gains=gains, match=match, pipeline=pipeline, examples=examples)
def draw_all(P, only=None):
    N = json.load(open(P + "/generated/pt2.json")); F = json.load(open(P + "/generated/pt2_fmt.json")); os.makedirs(P + "/figures/preview", exist_ok=True)
    for name, fn in FIGS.items():
        if only and name not in only: continue
        cv = fn(N, F, json.load(open(P + "/generated/examples2.json"))) if name == "examples" else fn(N, F)
        cv.save(f"{P}/figures/pt2_{name}", f"{P}/figures/preview/{name}_en.png", 1.6, name)
    return [n for n in FIGS if not only or n in only]
if __name__ == "__main__": print("paper figures:", ", ".join(draw_all(sys.argv[1].rstrip("/"), set(sys.argv[2:]) or None)))
