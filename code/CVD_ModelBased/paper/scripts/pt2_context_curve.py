#!/usr/bin/env python3
"""Curve figures for the paired group questions (2026-12-18, request: more frontier models and a clear curve on unseen entities). Text and tables of this result
belong to pt2_context.py. This script only draws, from rwe_ukb_expansion_20261130/multihop/out/cx_paper.json (cx26_paper.py). No number is created here.
Writes figures/pt2_context_curve.pdf  one column: pair accuracy on unseen entities against the share of pairs whose answer changes with the group
       figures/pt2_context_roc.pdf    appendix: share of pairs with a changed answer, pairs whose answer stays against pairs whose answer changes
       generated/numbers_ctxcurve.tex (macros nctx*), generated/fig_ctxcurve.tex and generated/fig_ctxroc.tex (ready floats, labels fig:ctxcurve and fig:ctxroc)
Usage: python3 scripts/pt2_context_curve.py"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pt2_figkit import Cv, C, tw, kind_of, FONT
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/acl2027_rwe_posttrain_v2/"
D = json.load(open("/path/to/workspace/rwe_ukb_expansion_20261130/multihop/out/cx_paper.json")); MO, DF = D["models"], D["diff"]
# key, macro code, short name in the figures (1 to 3 words), colour, dash. Blue = the trained model, grey = untrained, orange = control (roles of pt2_figkit.py)
SPEC = [("ours", "Ours", "trained 7B", C["a"], None), ("control", "Ctl", "control", C["e"], "5 4"), ("fliponly", "FlipOnly", "changing only", C["a"], None),
        ("base7", "BaseSeven", "untrained 7B", C["mute"], None), ("base14", "BaseFourteen", "untrained 14B", C["mute"], "5 4"), ("q3", "Qthree", "Qwen3 14B", C["mute"], "2 4"),
        ("sonnet", "Sonnet", "Sonnet 5.5", C["q"], None), ("sonnet46", "SonnetOld", "Sonnet 4.6", C["q"], "5 4"), ("haiku", "Haiku", "Haiku 5.5", C["t"], None), ("haiku45", "HaikuOld", "Haiku 4.5", C["t"], "5 4"),
        ("rule2", "Rule", "group rule", C["ink"], "2 4")]
FULL = lambda k: MO[k]["n_flip"] >= 0.98 * D["flip_pairs"] and MO[k]["n_stable"] >= 0.98 * D["stable_pairs"]
left_out = [s[0] for s in SPEC if s[0] in MO and not FULL(s[0])]; SPEC = [s for s in SPEC if s[0] in MO and FULL(s[0])]          # a model whose calls are not complete is left out
STAT = [("flip", "Flip"), ("stable", "Stable"), ("balanced", "Bal"), ("natural", "Nat"), ("cf", "Cf"), ("cs", "Cs"), ("when", "When"), ("graded", "Graded")]
M = {}
def f1(v, sign=False, nd=1):
    s = f"{abs(v):.{nd}f}"; return (("+" if round(v, nd) >= 0 else "$-$") + s) if sign else (("$-$" if round(v, nd) < 0 else "") + s)
def put(k, v):
    assert k.isalpha() and k not in M, k; M[k] = v
for key, code, *_ in SPEC:
    for st, sc in STAT:
        v = MO[key].get(st)
        if v is None: continue
        put(f"{code}{sc}", f1(v[0])); put(f"{code}{sc}Lo", f1(v[1])); put(f"{code}{sc}Hi", f1(v[2]))
    put(f"{code}SameFlip", f1(100 - MO[key]["cf"][0])); put(f"{code}Seeds", str(len(MO[key]["seeds"])))
    if key in DF:
        for st, sc in STAT[:7]:
            v = DF[key][st]; put(f"Vs{code}{sc}", f1(v[0], True)); put(f"Vs{code}{sc}Lo", f1(v[1], True)); put(f"Vs{code}{sc}Hi", f1(v[2], True))
        if DF[key].get("crossover") is not None and 0 < DF[key]["crossover"] < 100: put(f"Cross{code}", f"{DF[key]['crossover']:.0f}")
FR = [s for s in SPEC if s[0] in ("sonnet", "sonnet46", "haiku", "haiku45")]
put("FlipN", f"{D['flip_pairs']:,}"); put("StableN", f"{D['stable_pairs']:,}"); put("NatShare", f"{D['natural_share']:.1f}"); put("Clusters", str(D["clusters"])); put("Draws", f"{D['draws']:,}")
put("FrontierN", {1: "one", 2: "two", 3: "three", 4: "four"}.get(len(FR), str(len(FR))))
fb = [MO[s[0]]["balanced"][0] for s in FR]; put("FrontierBalMin", f1(min(fb))); put("FrontierBalMax", f1(max(fb)))
fd = [DF[s[0]]["balanced"] for s in FR]; put("VsFrontierBalMin", f1(min(v[0] for v in fd), True)); put("VsFrontierBalMinLo", f1(min(v[1] for v in fd), True)); put("VsFrontierAllAbove", "yes" if all(v[1] > 0 for v in fd) else "no")
put("FrontierFlipMax", f1(max(MO[s[0]]["flip"][0] for s in FR))); put("FrontierWhenMax", f1(max(MO[s[0]]["when"][0] for s in FR))); put("FrontierSameFlipMin", f1(min(100 - MO[s[0]]["cf"][0] for s in FR)))
os.makedirs(P + "generated", exist_ok=True); os.makedirs(P + "figures/preview", exist_ok=True)
open(P + "generated/numbers_ctxcurve.tex", "w").write("% written by scripts/pt2_context_curve.py\n" + "".join(f"\\newcommand{{\\nctx{k}}}{{{v}}}\n" for k, v in sorted(M.items())))
def sg(v): return f"{v:+.1f}".replace("-", "−")
def rot(c, x, y, t): c.add(f'<text transform="rotate(-90 {x} {y:.1f})" x="{x}" y="{y:.1f}" font-family="{FONT}" font-size="14.5" fill="{C["ink2"]}" text-anchor="middle">{t}</text>')
FRONTIER = ("sonnet", "sonnet46", "haiku", "haiku45")
def legend(c, y, items, value, chip, head1):
    """two columns of legend rows: line sample, short name, value, signed difference (trained model minus the row). Left = own models and references, right = frontier models"""
    xv, xd = 164, 172; cols = [(14, [s for s in items if s[0] not in FRONTIER]), (246, [s for s in items if s[0] in FRONTIER])]
    for x0, its in cols:
        if its: c.text(x0 + xv, y, head1, 14.5, fill=C["ink2"], anchor="end"); c.text(x0 + xd, y, "ahead by", 14.5, fill=C["ink2"])
    for x0, i, (key, code, short, col, dash) in [(x0, i, it) for x0, its in cols for i, it in enumerate(its)]:
        yy = y + 21 * (i + 1); c.line(x0, yy - 5, x0 + 26, yy - 5, col, 3.0 if key == "ours" else 2.2, dash)
        if key == "control": c.diamond(x0 + 13, yy - 5, col, 4.6)
        elif key == "fliponly": c.dot(x0 + 13, yy - 5, col, 4.4, hollow=True)
        c.text(x0 + 33, yy, short, 14.5, "bold" if key == "ours" else "normal"); c.text(x0 + xv, yy, f"{value(key):.1f}", 14.5, "bold" if key == "ours" else "normal", anchor="end")
        d = chip(key)
        if d: c.delta(x0 + xd, yy, sg(d[0]), kind_of(*d), 14.5)
    return y + 21 * max(len(its) for _, its in cols)
ORDER = ["ours", "control", "rule2", "base7", "base14", "q3", "fliponly", "sonnet", "sonnet46", "haiku", "haiku45"]; SPEC.sort(key=lambda s: ORDER.index(s[0]))
ROWS = lambda items: max(sum(s[0] in FRONTIER for s in items), sum(s[0] not in FRONTIER for s in items))
# ---------------------------------------------------------------------------------------------- main-text figure
LN = [s for s in SPEC if s[0] != "fliponly"]; nrow = ROWS(LN); W, xl, xr, yt, yb = 480, 62, 448, 78, 230
top = max([max(MO[s[0]]["stable"][0], MO[s[0]]["flip"][0]) for s in LN] + [MO[k]["mix"]["hi"][0] for k in ("ours", "sonnet") if k in MO]); YM = 80 if top <= 80 else 100
X = lambda v: xl + v / 100 * (xr - xl); Y = lambda v: yb - v / YM * (yb - yt); Hh = yb + 58 + 21 * nrow + 10
c = Cv(W, Hh); c.head(18, 17, 444, "Asked inside both groups", C["a"], 16.5, "unseen entities")
for t in range(0, YM + 1, 20): c.line(xl, Y(t), xr, Y(t), C["grid"], 1.1); c.text(xl - 8, Y(t) + 5, str(t), 14.5, fill=C["ink2"], anchor="end")
rot(c, 20, (yt + yb) / 2, "both questions right (%)")
c.line(X(50), yt - 4, X(50), yb, C["n"], 1.2, "3 4"); c.text(X(50), yt - 10, "equal mix", 14.5, fill=C["ink2"], anchor="middle")
c.line(X(D["natural_share"]), yt - 4, X(D["natural_share"]), yb, C["n"], 1.2, "3 4"); c.text(xl - 4, yt - 10, "cohort mix", 14.5, fill=C["ink2"])          # the cohort's own share of pairs whose answers differ
for key, col in (("sonnet", C["qf"]), ("ours", C["af"])):          # 95% bands of the frontier reference and of the trained model
    if key in MO:
        lo, hi = MO[key]["mix"]["lo"], MO[key]["mix"]["hi"]; pts = [(X(i), Y(min(YM, hi[i]))) for i in range(0, 101, 5)] + [(X(i), Y(max(0, lo[i]))) for i in range(100, -1, -5)]
        c.add(f'<polygon points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" fill="{col}" opacity="0.8"/>')
for key, code, short, col, dash in sorted(LN, key=lambda s: s[0] == "ours"):          # the trained model is drawn last, on top
    c.line(X(0), Y(MO[key]["stable"][0]), X(100), Y(MO[key]["flip"][0]), col, 3.4 if key == "ours" else 2.0, dash)
    if key == "control": c.diamond(X(50), Y(MO[key]["balanced"][0]), col, 5)
    else: c.dot(X(50), Y(MO[key]["balanced"][0]), col, 5.4 if key == "ours" else 4.2)
for t in (0, 25, 50, 75, 100): c.text(X(t), yb + 19, str(t), 14.5, fill=C["ink2"], anchor="middle")
c.text((xl + xr) / 2, yb + 39, "pairs whose answer changes with the group (%)", 14.5, fill=C["ink2"], anchor="middle")
legend(c, yb + 58, LN, lambda k: MO[k]["balanced"][0], lambda k: tuple(DF[k]["balanced"]) if k in DF else None, "equal mix")
c.save(P + "figures/pt2_context_curve", P + "figures/preview/pt2_context_curve.png", 1.6, "context curve"); print("curve figure", W, Hh, [s[0] for s in LN], "| left out (calls not complete):", left_out)
# ---------------------------------------------------------------------------------------------- appendix figure
RC = list(SPEC); nrow = ROWS(RC); xl, xr, yt, yb = 78, 398, 70, 390; X = lambda v: xl + v / 100 * (xr - xl); Y = lambda v: yb - v / 100 * (yb - yt); Hh = yb + 58 + 21 * nrow + 10
c = Cv(W, Hh); c.head(18, 17, 444, "Does the answer change when it should", C["a"], 16.5, None)
for t in (0, 25, 50, 75, 100):
    c.line(xl, Y(t), xr, Y(t), C["grid"], 1.1); c.line(X(t), yt, X(t), yb, C["grid"], 1.1); c.text(xl - 8, Y(t) + 5, str(t), 14.5, fill=C["ink2"], anchor="end"); c.text(X(t), yb + 19, str(t), 14.5, fill=C["ink2"], anchor="middle")
c.line(X(0), Y(0), X(100), Y(100), C["n"], 1.4, "3 4"); rot(c, 26, (yt + yb) / 2, "changed, pairs whose answer changes (%)")
c.text((xl + xr) / 2, yb + 39, "changed, pairs whose answer stays (%)", 14.5, fill=C["ink2"], anchor="middle")
for key, code, short, col, dash in sorted(RC, key=lambda s: s[0] == "ours"):
    r = MO[key]; px, py = r["cs"][0], r["cf"][0]
    if "roc" in r and key in ("ours", "control"): c.poly([(X(i), Y(100 * r["roc"][i])) for i in range(101)], col, 3.2 if key == "ours" else 1.8, dash)
    if key == "control": c.diamond(X(px), Y(py), col, 5)
    elif key == "fliponly": c.dot(X(px), Y(py), col, 5, hollow=True)
    else: c.dot(X(px), Y(py), col, 5.6 if key == "ours" else 4.4)
legend(c, yb + 58, RC, lambda k: MO[k]["when"][0], lambda k: tuple(DF[k]["when"]) if k in DF else None, "knows when")
c.save(P + "figures/pt2_context_roc", P + "figures/preview/pt2_context_roc.png", 1.6, "context roc"); print("roc figure", W, Hh, [s[0] for s in RC])
# ---------------------------------------------------------------------------------------------- ready floats (captions keep the punctuation rule: no semicolon, dash or colon)
open(P + "generated/fig_ctxcurve.tex", "w").write("% written by scripts/pt2_context_curve.py\n" + "\n".join([r"\begin{figure}[t]", r"\centering", r"\includegraphics[width=\columnwidth]{figures/pt2_context_curve.pdf}",
    r"\caption{Pair accuracy on entities never trained on, as the share of pairs whose cohort answer changes with the group goes from none to all. Dots mark the equal mix, a chosen reference. The left rule marks the cohort's own mix (\nctxNatShare\%). Bands are 95\% intervals. Chips give the trained model minus that row.}",
    r"\label{fig:ctxcurve}", r"\end{figure}"]) + "\n")
open(P + "generated/fig_ctxroc.tex", "w").write("% written by scripts/pt2_context_curve.py\n" + "\n".join([r"\begin{figure}[t]", r"\centering", r"\includegraphics[width=\columnwidth]{figures/pt2_context_roc.pdf}",
    r"\caption{Share of pairs in which a model gives two different answers to the two questions of a pair, for pairs whose cohort answer stays the same (horizontal) and pairs whose cohort answer changes (vertical). On the dashed diagonal a model changes its answer as often where it should not as where it should. The curves of the trained model and of its control vary how large a shift in the option scores counts as a changed answer. The legend gives 50 plus half the height of a point above the diagonal, and the trained model minus that row.}",
    r"\label{fig:ctxroc}", r"\end{figure}"]) + "\n")
print(len(M), "macros")
