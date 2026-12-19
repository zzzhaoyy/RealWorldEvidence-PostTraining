#!/usr/bin/env python3
"""CANDIDATE motivation figure built on effect-modification exceptions (2026-12-04, request: "APOE -> dementia, stronger in smokers or non-smokers - why not
such examples"). Not in the paper yet: the trained model of the paper is not tested on effect-modification questions (see downstream/d42_em_examples.py).
Two UK Biobank effect-modification questions whose answer goes against the textbook rule (the lower-risk group shows the stronger effect) and that Opus and
Sonnet answer wrongly in both orders of A/B (closed-book, clean calls, d41_frontier_examples.py); the held-out regions H1 and H2 give the answer (aggregates).
Bottom strip: the same frontier models on all 110 exceptions vs 60 random questions that follow the rule (right in both orders).
Output: <paper dir>/figures/pt2_motivation_em.{svg,pdf} + preview PNG.   Usage: python pt2_motivation_em_figure.py <paper dir>"""
import os, sys, json, math, subprocess
P = sys.argv[1].rstrip("/"); OUT = P + "/figures"
E = json.load(open("/path/to/workspace/rwe_ukb_expansion_20261130/downstream/out/em_examples.json"))
X1, X2, R = E["examples"]["apoe_age"], E["examples"]["lpa_sex"], E["rates"]
assert X1["id"] == "G_rs429358|G2D|dementia|age" and X1["gold"] == "people aged 60 or older at baseline"
assert X2["id"] == "G_rs3798220|G2B|lpa|sex" and X2["gold"] == "men"
FONT = "Nimbus Sans, Liberation Sans, DejaVu Sans, sans-serif"
C = dict(q="#7B5BC6", qf="#F1ECFB", a="#2F6DB5", af="#E7F0FB", g="#2E8B57", gf="#E4F4EA", d="#46667C", df="#EAF0F4", e="#D9822B", ef="#FDF1E3",
         j="#B5433A", jf="#FBEAE7", ink="#1F2A37", ink2="#4A5965", line="#9AA5B1", visor="#24314A", eye="#7FE3FF", mute="#8C96A0")
S = []
def add(x): S.append(x)
def esc(s): return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
def text(x, y, s, size=17, weight="normal", fill=C["ink"], anchor="middle", style="normal"):
    add(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" font-style="{style}" fill="{fill}" text-anchor="{anchor}">{esc(s)}</text>')
def rrect(x, y, w, h, r=12, fill="#fff", stroke=None, sw=2, dash=None, opacity=1):
    st = f'stroke="{stroke}" stroke-width="{sw}"' if stroke else 'stroke="none"'; ds = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" {st}{ds} opacity="{opacity}"/>')
def shadow_rect(x, y, w, h, r=12, fill="#fff", stroke=None, sw=2, dash=None):
    rrect(x + 2, y + 3, w, h, r, fill="#000", opacity=0.07); rrect(x, y, w, h, r, fill, stroke, sw, dash)
def pill(x, y, w, h, s, fill, size=16, color="#fff", weight="bold"):
    rrect(x, y, w, h, h / 2, fill); text(x + w / 2, y + h / 2 + size * 0.36, s, size, weight, color)
def robot(x, y, col, emblem, s=1.0):
    add(f'<g transform="translate({x},{y}) scale({s})">')
    add(f'<line x1="40" y1="10" x2="40" y2="1" stroke="{col}" stroke-width="3"/><circle cx="40" cy="1" r="4.5" fill="{col}"/>')
    add(f'<rect x="4" y="21" width="9" height="17" rx="3" fill="{col}"/><rect x="67" y="21" width="9" height="17" rx="3" fill="{col}"/>')
    add(f'<rect x="11" y="9" width="58" height="41" rx="15" fill="#fff" stroke="{col}" stroke-width="3"/>')
    add(f'<rect x="18" y="16" width="44" height="25" rx="10" fill="{C["visor"]}"/>')
    add(f'<ellipse cx="31" cy="27" rx="4.2" ry="5.2" fill="{C["eye"]}"/><ellipse cx="49" cy="27" rx="4.2" ry="5.2" fill="{C["eye"]}"/>')
    add(f'<path d="M34 37 Q40 33 46 37" stroke="{C["eye"]}" stroke-width="2" fill="none" stroke-linecap="round"/>')   # unsure mouth
    add(f'<rect x="34" y="49" width="12" height="6" fill="#C9D1D9"/>')
    add(f'<rect x="7" y="58" width="10" height="22" rx="5" fill="{col}" opacity="0.85"/><rect x="63" y="58" width="10" height="22" rx="5" fill="{col}" opacity="0.85"/>')
    add(f'<rect x="17" y="54" width="46" height="34" rx="11" fill="{col}"/><circle cx="40" cy="71" r="11" fill="#fff"/>')
    add(f'<g transform="translate(40,71)">{emblem}</g></g>')
EM_Q = f'<text x="0" y="6.5" font-family="{FONT}" font-size="18" font-weight="bold" fill="{C["mute"]}" text-anchor="middle">?</text>'
def cylinder(x, y, w, h, col, fill):
    e = w * 0.16
    add(f'<path d="M{x} {y + e} L{x} {y + h - e} A{w / 2} {e} 0 0 0 {x + w} {y + h - e} L{x + w} {y + e}" fill="{fill}" stroke="{col}" stroke-width="2.2"/>')
    add(f'<ellipse cx="{x + w / 2}" cy="{y + e}" rx="{w / 2}" ry="{e}" fill="#fff" stroke="{col}" stroke-width="2.2"/>')
    for k in (0.42, 0.7): add(f'<path d="M{x} {y + h * k} A{w / 2} {e} 0 0 0 {x + w} {y + h * k}" fill="none" stroke="{col}" stroke-width="1.4" opacity="0.6"/>')
def lock(cx, cy, col, s=1.0):
    add(f'<g transform="translate({cx},{cy}) scale({s})"><path d="M-8 -2 L-8 -9 A8 8 0 0 1 8 -9 L8 -2" fill="none" stroke="{col}" stroke-width="3.2"/>'
        f'<rect x="-12" y="-3" width="24" height="18" rx="4" fill="{col}"/><circle cx="0" cy="5" r="2.6" fill="#fff"/><rect x="-1" y="5" width="2" height="5" fill="#fff"/></g>')
def capsule(cx, cy, s=1.0):
    add(f'<g transform="translate({cx},{cy}) rotate(-35) scale({s})"><rect x="-18" y="-8" width="36" height="16" rx="8" fill="#fff" stroke="{C["e"]}" stroke-width="2"/>'
        f'<path d="M0 -8 L-10 -8 A8 8 0 0 0 -10 8 L0 8 Z" fill="{C["e"]}"/></g>')
def dna(cx, cy):
    p1 = " ".join(f'{"M" if i == 0 else "L"}{cx - 16 + i * 2} {cy + 9 * math.sin(i * 0.39)}' for i in range(17))
    p2 = " ".join(f'{"M" if i == 0 else "L"}{cx - 16 + i * 2} {cy - 9 * math.sin(i * 0.39)}' for i in range(17))
    add(f'<path d="{p1}" stroke="{C["q"]}" stroke-width="2.5" fill="none"/><path d="{p2}" stroke="{C["g"]}" stroke-width="2.5" fill="none"/>')
    for i in (2, 6, 10, 14): add(f'<line x1="{cx - 16 + i * 2}" y1="{cy + 9 * math.sin(i * 0.39)}" x2="{cx - 16 + i * 2}" y2="{cy - 9 * math.sin(i * 0.39)}" stroke="{C["line"]}" stroke-width="1.6"/>')
def mark(cx, cy, ok, r=9):
    add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{C["g"] if ok else C["j"]}"/>')
    add(f'<path d="M{cx - r * 0.42} {cy} L{cx - r * 0.1} {cy + r * 0.36} L{cx + r * 0.48} {cy - r * 0.36}" stroke="#fff" stroke-width="2.4" fill="none" stroke-linecap="round"/>' if ok else
        f'<path d="M{cx - r * 0.38} {cy - r * 0.38} L{cx + r * 0.38} {cy + r * 0.38} M{cx + r * 0.38} {cy - r * 0.38} L{cx - r * 0.38} {cy + r * 0.38}" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/>')
add('<defs>' + "".join(f'<marker id="ah_{k}" viewBox="0 0 10 10" refX="6" refY="5" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" orient="auto"><path d="M0 0 L10 5 L0 10 Z" fill="{v}"/></marker>'
                       for k, v in (("j", C["j"]), ("g", C["g"]), ("k", C["ink2"]))) + '</defs>')
def arrow(d, col="k", sw=2.6, dash=None):
    ds = f' stroke-dasharray="{dash}"' if dash else ""; color = {"k": C["ink2"]}.get(col) or C[col]
    add(f'<path d="{d}" stroke="{color}" stroke-width="{sw}" fill="none" stroke-linecap="round" marker-end="url(#ah_{col})"{ds}/>')
FR = [("claude-opus-5-5", "Opus 5.5"), ("claude-sonnet-5-5", "Sonnet 5.5"), ("claude-haiku-5-5", "Haiku 5.5")]
def tw(s, size, bold=False): return len(s) * size * (0.56 if bold else 0.52)   # approximate text width
def chip(x, y, letter, col, filled=True, size=14):
    rrect(x, y - 15, 20, 20, 5, col if filled else "#fff", col, 1.5); text(x + 10, y, letter, size, "bold", "#fff" if filled else col)
W, H = 660, 686
add(f'<rect width="{W}" height="{H}" fill="#fff"/>')
SHOW = {"people younger than 60 at baseline": "under 60", "people aged 60 or older at baseline": "60 or older", "no clear difference": "no difference"}
def sh(o): return SHOW.get(o, o)
def shr(o): return "no diff." if o == "no clear difference" else sh(o)   # reply rows are narrow
def block(y0, tag, use, icon, q_lines, ex, axis, fmt):
    """multiple-choice question card -> (left) what each frontier LLM replies, closed-book, in both orders of A/B | (right) the cohort's held-out regions"""
    opts = ex["options"]; gold = "ABC"[opts.index(ex["gold"])]
    shadow_rect(12, y0, 636, 124, 12, C["qf"], "#CDBFEA", 1.6)
    icon(44, y0 + 62)
    pill(78, y0 + 9, tw(tag, 15.5, True) + 24, 24, tag, C["q"], 15.5)
    text(78 + tw(tag, 15.5, True) + 34, y0 + 26, use, 15, "normal", C["q"], "start", "italic")
    for i, l in enumerate(q_lines): text(78, y0 + 54 + i * 20, l, 16.5, "bold", C["ink"], "start")
    text(78, y0 + 108, "Multiple choice:", 14, "normal", C["ink2"], "start"); x = 78 + tw("Multiple choice:", 14) + 10
    for k, o in enumerate(opts):
        lab = sh(o); w = 20 + 8 + tw(lab, 14.5) + 10
        rrect(x, y0 + 91, w, 24, 7, "#fff", "#CDBFEA", 1.3); chip(x + 2, y0 + 110, "ABC"[k], C["q"], True, 13.5); text(x + 28, y0 + 108, lab, 14.5, "normal", C["ink"], "start"); x += w + 8
    yb = y0 + 142
    arrow(f"M176 {y0 + 124} L176 {yb - 4}", "j", 2.4); arrow(f"M500 {y0 + 124} L500 {yb - 4}", "g", 2.4)
    # left: each frontier model's reply as asked, and with A and B swapped (mapped back to the option)
    rrect(12, yb, 328, 112, 12, C["jf"], "#E8B9B3", 1.6)
    text(24, yb + 22, "LLMs reply · closed-book", 15.5, "bold", C["j"], "start")
    for k in range(3): robot(246 + k * 18, yb + 3 + (k % 2) * 3, C["mute"], EM_Q, 0.3)
    text(112, yb + 41, "as asked", 12.5, "bold", C["ink2"], "start"); text(232, yb + 41, "A, B swapped", 12.5, "bold", C["ink2"], "start")
    for k, (m, n) in enumerate(FR):
        y = yb + 59 + k * 21; a0, a1 = ex["answers"][m]
        text(24, y, n, 14, "normal", C["ink2"], "start")
        chip(112, y + 1, "ABC"[opts.index(a0)], C["g"] if a0 == ex["gold"] else C["j"], True, 13.5)
        text(138, y, shr(a0), 14, "bold", C["ink"], "start"); mark(219, y - 5, a0 == ex["gold"], 7)
        text(232, y, shr(a1), 14, "bold", C["ink"], "start"); mark(326, y - 5, a1 == ex["gold"], 7)
    # right: the cohort
    rrect(352, yb, 296, 112, 12, C["gf"], "#A8D5BA", 1.6)
    cylinder(362, yb + 10, 28, 36, C["d"], C["df"]); lock(376, yb + 34, C["d"], 0.5)
    text(398, yb + 22, "UK Biobank · held-out H1, H2", 15, "bold", C["g"], "start")
    text(398, yb + 42, f"answer: {gold}", 15, "bold", C["g"], "start")
    lo, hi, ticks, tr = axis; x0, x1 = 490, 570; sx = lambda v: x0 + (tr(v) - tr(lo)) / (tr(hi) - tr(lo)) * (x1 - x0)
    for i, o in enumerate(opts[:2]):
        y = yb + 66 + i * 22; g = o == ex["gold"]; col = C["g"] if g else C["d"]
        chip(364, y + 1, "ABC"[i], col, g, 13.5); text(390, y, sh(o), 14, "bold" if g else "normal", C["ink"], "start")
        for j, f in enumerate(("H1", "H2")):
            m, se = ex["regions"][o][f]; yy = y - 5 + (j * 6 - 3)
            add(f'<line x1="{sx(fmt[0](m - 1.96 * se))}" y1="{yy}" x2="{sx(fmt[0](m + 1.96 * se))}" y2="{yy}" stroke="{col}" stroke-width="1.6"/>')
            add(f'<circle cx="{sx(fmt[0](m))}" cy="{yy}" r="3.2" fill="{col}"/>' if j == 0 else f'<rect x="{sx(fmt[0](m)) - 3}" y="{yy - 3}" width="6" height="6" fill="{col}"/>')
        text(642, y, fmt[1](ex["regions"][o]["pooled"][0]), 14.5, "bold" if g else "normal", C["ink"], "end")
    for t in ticks: text(sx(t), yb + 106, f"{t:g}", 12.5, "normal", C["ink2"])
# ---------------------------------------------------------------- example 1: APOE e4 -> dementia, by age (training-split entity; frontier models only)
block(10, "Trial enrichment", "APOE-targeted dementia drugs", dna,
      ["Each copy of APOE ε4 (rs429358) raises the odds of dementia.", "In which group is this effect stronger (per-allele OR)?"],
      X1, (1.8, 3.6, (2, 3), math.log), (math.exp, lambda v: f"OR {math.exp(v):.2f}"))
# ---------------------------------------------------------------- example 2: LPA variant -> Lp(a), by sex (test split)
block(280, "Target validation", "Lp(a)-lowering drugs", dna,
      ["Each copy of LPA variant rs3798220 raises Lp(a). In which", "group is this effect stronger (SD per allele)?"],
      X2, (0.6, 1.3, (0.75, 1.0, 1.25), lambda v: v), (lambda v: v, lambda v: f"{v:+.2f} SD"))
# ---------------------------------------------------------------- strip: frontier models, questions that follow the rule vs exceptions
y0 = 550; rrect(12, y0, 636, 128, 12, "#F7F8FA", "#D5DAE0", 1.4)
na, nw = R["rate_sub_against"]["claude-opus-5-5"]["n"], R["rate_sub_with"]["claude-opus-5-5"]["n"]
text(24, y0 + 20, "UK Biobank questions of this kind · right in both orders (%)", 14.5, "bold", C["ink"], "start")
add(f'<circle cx="30" cy="{y0 + 35}" r="5" fill="{C["g"]}"/>'); text(40, y0 + 39.5, f"{nw} that follow the rule (lower-risk group stronger)", 13, "normal", C["ink2"], "start")
add(f'<circle cx="388" cy="{y0 + 35}" r="5" fill="{C["j"]}"/>'); text(398, y0 + 39.5, f"all {na} exceptions to it", 13, "normal", C["ink2"], "start")
lo, hi = 0, 100; x0, x1 = 130, 610; sx = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
for t in (0, 33, 50, 100):
    add(f'<line x1="{sx(t)}" y1="{y0 + 50}" x2="{sx(t)}" y2="{y0 + 108}" stroke="{C["line"]}" stroke-width="1" stroke-dasharray="{"3 3" if t == 33 else "1 3"}"/>')
    text(sx(t), y0 + 121, "chance 33" if t == 33 else str(t), 12, "normal", C["ink2"])
for k, (m, n) in enumerate(FR):
    y = y0 + 61 + k * 20; w, a = R["rate_sub_with"][m]["acc_both_orders"], R["rate_sub_against"][m]["acc_both_orders"]
    text(24, y + 4.5, n, 13.5, "normal", C["ink2"], "start")
    add(f'<line x1="{sx(a)}" y1="{y}" x2="{sx(w)}" y2="{y}" stroke="{C["line"]}" stroke-width="2"/>')
    add(f'<circle cx="{sx(w)}" cy="{y}" r="5.5" fill="{C["g"]}" stroke="#fff" stroke-width="1.5"/>'); add(f'<circle cx="{sx(a)}" cy="{y}" r="5.5" fill="{C["j"]}" stroke="#fff" stroke-width="1.5"/>')
    text(sx(a) - 9, y + 4.5, f"{a:.0f}", 12.5, "bold", C["j"], "end"); text(sx(w) + 9, y + 4.5, f"{w:.0f}", 12.5, "bold", C["g"], "start")
svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">' + "\n".join(S) + "</svg>"
p = OUT + "/pt2_motivation_em.svg"; open(p, "w").write(svg)
subprocess.run(["rsvg-convert", "-f", "pdf", "-o", OUT + "/pt2_motivation_em.pdf", p], check=True)
subprocess.run(["rsvg-convert", "-f", "png", "-z", "2", "-o", OUT + "/preview/pt2_motivation_em.png", p], check=True); print("written", p)
