#!/usr/bin/env python3
"""Figure 'Against the prior' of the post-training paper (one column). Every number is read from generated/numbers_rev.tex (pt2_numbers_rev.py);
a row whose runs do not exist yet is left out. Drawn with the kit of the other figures (pt2_figkit.py).
Usage: python3 scripts/pt2_prior_figure.py -> acl2027_rwe_posttrain_v2/figures/pt2_prior.{svg,pdf}, figures/preview/pt2_prior.png"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pt2_figkit import Cv, C, tw, kind_of
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/acl2027_rwe_posttrain_v2/"
M = dict(re.findall(r"\\newcommand\{\\nrv(\w+)\}\{(.*)\}", open(P + "generated/numbers_rev.tex").read()))
def num(k):
    v = M.get(k, "??"); return None if v == "??" else float(v.replace("$-$", "-").replace(",", ""))
def sg(v): return f"{v:+.1f}".replace("-", "−")
# rows: label, start (without the evidence), end (true evidence), control (matched or reassigned), difference key (true - control), entity-blind reference
EM = [("unseen entities", "EmBaseSevenFc", "EmEmFc", "EmEmEpFc", "EmEmVsEp", "EmBlindRule")]
EV = [("verdicts · 2 entities", "XvTwoPwInRef", "XvTwoPwInTrue", "XvTwoPwInMatched", "XvTwoPwInTrueVsMatched", None),
      ("verdicts · 2 targets", "XvOnePwInRef", "XvOnePwInTrue", "XvOnePwInMatched", "XvOnePwInTrueVsMatched", "XvOnePwInRule"),
      ("facts · 2 entities", "XfTwoPwInRef", "XfTwoPwInTrue", "XfTwoPwInPerm", "XfTwoPwInTrueVsPerm", None),
      ("other entities", "XvTwoPwOutRef", "XvTwoPwOutTrue", "XvTwoPwOutMatched", "XvTwoPwOutTrueVsMatched", None)]
EM = [r for r in EM if num(r[1]) is not None and num(r[2]) is not None]; EV = [r for r in EV if all(num(k) is not None for k in r[1:5])]
rh = 30; H = 64 + 30 + rh * len(EM) + 34 + rh * len(EV) + 78
c = Cv(480, H); c.card(6, 6, 468, H - 12, 14, C["panel"], C["edge"]); c.head(18, 17, 444, "Correcting the prior", C["a"], 16.5, "forced choice")
xl, xr = 200, 372; X = lambda v: xl + v / 100 * (xr - xl)
def grid(y0, y1):
    for t in (0, 25, 50, 75, 100): c.line(X(t), y0, X(t), y1, C["grid"] if t != 50 else C["n"], 1.1, None if t != 50 else "3 4")
def row(y, lab, a, b, p, dk, rk, icon):
    va, vb = num(a), num(b); vp = num(p) if p else None
    c.text(20, y + 5, lab, 14.5, maxw=xl - 26)
    if rk and num(rk) is not None: c.line(X(num(rk)), y - 10, X(num(rk)), y + 10, C["ink"], 3)
    if abs(X(vb) - X(va)) > 14:
        c.arrow(X(va) + (6 if vb > va else -6), y, X(vb) - (7 if vb > va else -7), y, C["a"], 3, head=8)
    c.dot(X(va), y, C["mute"], 5.5, hollow=True); c.dot(X(vb), y, C["a"], 6.2)
    if vp is not None: c.diamond(X(vp), y, C["e"], 6)
    d = num(dk); lo, hi = num(dk + "Lo"), num(dk + "Hi")
    if d is not None: c.delta(382, y + 5, sg(d), kind_of(d, lo, hi), 14.5)
def people(x, y, col):
    """two small person glyphs: a question about groups of people"""
    for dx, sc in ((0, 1.0), (9, 0.85)):
        c.add(f'<circle cx="{x + dx:.1f}" cy="{y - 9 * sc:.1f}" r="{3.6 * sc:.1f}" fill="{col}"/><path d="M{x + dx - 6 * sc:.1f} {y + 4:.1f} Q{x + dx:.1f} {y - 6 * sc:.1f} {x + dx + 6 * sc:.1f} {y + 4:.1f} Z" fill="{col}"/>')
y = 64; people(26, y + 3, C["d"]); c.text(46, y + 4, "Which group has the stronger effect?", 14.5, "bold", C["d"], maxw=420); y0 = y + 16
grid(y0, y0 + rh * len(EM) + 2); y = y0 + 16
for r in EM: row(y, *r, "bot"); y += rh
y += 14; c.db(28, y - 1, C["d"], True, 0.7); c.text(46, y + 4, "Evidence about the entity, prior-wrong", 14.5, "bold", C["d"], maxw=420); y0 = y + 16
grid(y0, y0 + rh * len(EV) + 2); y = y0 + 16
for r in EV: row(y, *r, "db"); y += rh
for t in (0, 50, 100): c.text(X(t), y + 6, str(t), 14.5, fill=C["ink2"], anchor="middle")
yl = y + 30; c.dot(26, yl - 5, C["mute"], 5.5, hollow=True); x = 38 + c.text(38, yl, "before", 14.5, fill=C["ink2"]) + 14
c.dot(x, yl - 5, C["a"], 6); x += 12 + c.text(x + 12, yl, "true answers", 14.5, fill=C["ink2"]) + 14; c.diamond(x, yl - 5, C["e"], 6); x += 12 + c.text(x + 12, yl, "control", 14.5, fill=C["ink2"]) + 14
c.line(x, yl - 13, x, yl + 3, C["ink"], 3); c.text(x + 9, yl, "blind rule", 14.5, fill=C["ink2"])
c.delta(20, yl + 22, "+x", "up", 14.5); c.text(66, yl + 22, "true − control, interval excludes 0", 14.5, fill=C["ink2"])
os.makedirs(P + "figures/preview", exist_ok=True); c.save(P + "figures/pt2_prior", P + "figures/preview/pt2_prior.png", 1.6, "prior")
print("written", 480, H, len(EM), len(EV))
