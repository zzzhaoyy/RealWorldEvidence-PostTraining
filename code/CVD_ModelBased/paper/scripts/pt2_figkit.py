#!/usr/bin/env python3
"""Drawing kit of the post-training paper's figures (restyle of 2026-12-08: panels, header pills, icons, arrows, green / red delta chips).
Plain SVG, converted with rsvg-convert. Canvas convention: a full-width figure is 1000 units wide, a one-column figure 480, so that one unit is 0.455 pt in print
and the text floor of 14.5 units is 6.6 pt. Text widths are measured with the real font (Nimbus Sans); every text box is recorded and Cv.check() reports
overlapping boxes, so a collision is an error of the script and not something found by eye.
Colour roles: blue = the trained model, grey = the untrained model, orange / purple / teal = further series; GREEN and RED are reserved for the sign of a difference
(always with an arrow head) and for right / wrong marks. No number is created here: callers pass values read from the generated JSON files."""
import math, os, subprocess
from PIL import ImageFont
FD = "/usr/share/fonts/urw-base35/NimbusSans-"; FONT = "Nimbus Sans, Liberation Sans, DejaVu Sans, sans-serif"
C = dict(ink="#1F2A37", ink2="#4A5965", mute="#8C96A0", line="#9AA5B1", grid="#E6EAEE", panel="#ffffff", edge="#D5DCE4", white="#ffffff",
         a="#2F6DB5", af="#E7F0FB", e="#D9822B", ef="#FDF1E3", q="#7B5BC6", qf="#F1ECFB", t="#1B9AAA", tf="#E1F3F5", d="#46667C", df="#EAF0F4",
         g="#2E8B57", gf="#E4F4EA", j="#B5433A", jf="#FBEAE7", n="#6B7783", nf="#EEF1F4", visor="#24314A", eye="#7FE3FF")
_F = {}
def tw(s, size, weight="normal", style="normal"):
    key = {("normal", "normal"): "Regular", ("bold", "normal"): "Bold", ("normal", "italic"): "Italic", ("bold", "italic"): "BoldItalic"}[("bold" if weight in ("bold", 600, 700) else "normal", style)]
    if key not in _F: _F[key] = ImageFont.truetype(FD + key + ".otf", 100)
    return _F[key].getlength(str(s)) * size / 100
def esc(s): return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
def num(v, nd=1, sign=False): return (f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}").replace("-", "−")
class Cv:
    def __init__(s, w, h, floor=14.5): s.w, s.h, s.o, s.boxes, s.floor, s._mk = w, h, [], [], floor, set()
    def add(s, x): s.o.append(x)
    # ------------------------------------------------------------------ text
    def text(s, x, y, t, size=16, weight="normal", fill=None, anchor="start", style="normal", maxw=None, floor=None, track=True):
        fill = fill or C["ink"]; floor = floor or s.floor
        if maxw:
            while tw(t, size, weight, style) > maxw and size > floor: size -= 0.25
            assert tw(t, size, weight, style) <= maxw + 0.5, ("text does not fit", t, size, round(tw(t, size, weight, style)), maxw)
        assert size >= floor - 1e-6, ("text below the size floor", t, size)
        wd = tw(t, size, weight, style); x0 = x if anchor == "start" else x - wd if anchor == "end" else x - wd / 2
        if track: s.boxes.append((x0, y - 0.74 * size, x0 + wd, y + 0.20 * size, str(t)))
        assert x0 >= -0.5 and x0 + wd <= s.w + 0.5, ("text outside the canvas", t, round(x0), round(x0 + wd))
        s.add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size:g}" font-weight="{weight}" font-style="{style}" fill="{fill}" text-anchor="{anchor}">{esc(t)}</text>'); return wd
    def lines(s, x, y, rows, size=16, gap=None, **kw):
        for i, r in enumerate(rows): s.text(x, y + i * (gap or size * 1.22), r, size, **kw)
    def check(s, name=""):
        bad = []
        for i, a in enumerate(s.boxes):
            for b in s.boxes[i + 1:]:
                if min(a[2], b[2]) - max(a[0], b[0]) > 1.0 and min(a[3], b[3]) - max(a[1], b[1]) > 1.0: bad.append((a[4], b[4]))
        assert not bad, (name, "overlapping text", bad[:6])
    # ------------------------------------------------------------------ boxes
    def rrect(s, x, y, w, h, r=10, fill="#fff", stroke=None, sw=1.6, dash=None, opacity=1):
        st = f'stroke="{stroke}" stroke-width="{sw}"' if stroke else 'stroke="none"'; ds = f' stroke-dasharray="{dash}"' if dash else ""
        s.add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" {st}{ds}' + (f' opacity="{opacity}"' if opacity != 1 else "") + "/>")
    def card(s, x, y, w, h, r=12, fill="#fff", stroke=None, sw=1.6, dash=None):
        """plain style (2026-12-10, request: white background, no panel boxes): a card draws nothing; layout code may still call it"""
        return
    def pill(s, x, y, t, fill, size=15, color="#fff", weight="bold", h=None, w=None, pad=12):
        h = h or size + 11; w = w or tw(t, size, weight) + 2 * pad; s.rrect(x, y, w, h, h / 2, fill); s.text(x + w / 2, y + h / 2 + size * 0.35, t, size, weight, color, "middle"); return w
    def head(s, x, y, w, t, col, size=16.5, sub=None, icon=None):
        """panel title: a filled pill with an optional icon, and a grey sub-title to its right"""
        # 2026-12-10 (second pass, request: plain was too dull, earlier version too busy): white background, no pill; a panel letter becomes a small filled
        # disc in the panel colour, other titles get a short colour bar; a thin colour rule runs under the title across the panel width
        import re as _re
        m = _re.match(r"^([a-h])\s+(.*)$", t); yb = y + (size + 11) / 2 + 5.6; x0 = x
        if m:
            s.add(f'<circle cx="{x + 11:.1f}" cy="{yb - size * 0.36:.1f}" r="11" fill="{col}"/>'); s.text(x + 11, yb - size * 0.36 + 5.2, m.group(1), 14.5, "bold", "#fff", "middle"); x += 28; t = m.group(2)
        else:
            s.rrect(x, yb - size * 0.86, 4.5, size * 1.0, 2.2, col); x += 13
        ww = s.text(x, yb, t, size, "bold", C["ink"])
        if sub: s.text(x + ww + 10, yb - 0.3, sub, 15, fill=C["ink2"], maxw=w - (x - x0) - ww - 12)
        s.line(x0, yb + 9, x0 + w, yb + 9, col, 1.6); s.add(f'<line x1="{x0:.1f}" y1="{yb + 9:.1f}" x2="{x0 + 60:.1f}" y2="{yb + 9:.1f}" stroke="{col}" stroke-width="3.2" stroke-linecap="round"/>')
        return ww
    def tri(s, cx, cy, r, up, col):
        d = -1 if up else 1; s.add(f'<path d="M{cx - r:.1f} {cy - d * r * 0.62:.1f} L{cx + r:.1f} {cy - d * r * 0.62:.1f} L{cx:.1f} {cy + d * r * 0.9:.1f} Z" fill="{col}"/>')
    def delta(s, x, y, t, kind, size=15, anchor="start", bare=True):          # plain style (2026-12-10): no tinted chip background by default
        """signed difference with an arrow head. kind 'up' (green), 'down' (red), 'flat' (grey: the interval includes zero), 'plain' (bold ink: no interval exists). (x, y) is the
        text baseline; returns the width. With bare=False the chip has a tinted background."""
        col, bg = {"up": (C["g"], C["gf"]), "down": (C["j"], C["jf"]), "flat": (C["n"], C["nf"]), "plain": (C["ink"], C["nf"])}[kind]
        tr = kind in ("up", "down"); wt = tw(t, size, "bold"); w = wt + (size * 0.95 if tr else 0) + (14 if not bare else 0)
        x0 = x if anchor == "start" else x - w if anchor == "end" else x - w / 2
        if not bare: s.rrect(x0, y - size * 0.98, w, size * 1.42, size * 0.5, bg)
        xx = x0 + (7 if not bare else 0)
        if tr: s.tri(xx + size * 0.36, y - size * 0.33, size * 0.36, kind == "up", col); xx += size * 0.95
        s.text(xx, y, t, size, "bold", col); return w
    def mark(s, cx, cy, ok, r=9):
        s.add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{C["g"] if ok else C["j"]}"/>')
        s.add(f'<path d="M{cx - r * 0.42:.1f} {cy:.1f} L{cx - r * 0.1:.1f} {cy + r * 0.36:.1f} L{cx + r * 0.48:.1f} {cy - r * 0.36:.1f}" stroke="#fff" stroke-width="{r * 0.27:.1f}" fill="none" stroke-linecap="round"/>' if ok else
              f'<path d="M{cx - r * 0.38:.1f} {cy - r * 0.38:.1f} L{cx + r * 0.38:.1f} {cy + r * 0.38:.1f} M{cx + r * 0.38:.1f} {cy - r * 0.38:.1f} L{cx - r * 0.38:.1f} {cy + r * 0.38:.1f}" stroke="#fff" stroke-width="{r * 0.27:.1f}" stroke-linecap="round"/>')
    def badge(s, cx, cy, n, fill, r=12, size=15):
        s.add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="#fff" stroke-width="2.4"/>'); s.text(cx, cy + size * 0.36, str(n), size, "bold", "#fff", "middle", track=False)
    # ------------------------------------------------------------------ lines, arrows, marks of a chart
    def line(s, x1, y1, x2, y2, col=None, sw=1.2, dash=None, cap="round"):
        s.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col or C["grid"]}" stroke-width="{sw}" stroke-linecap="{cap}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    def poly(s, pts, col, sw=3, dash=None):
        s.add('<polyline points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + f'" fill="none" stroke="{col}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    def arrow(s, x1, y1, x2, y2, col, sw=2.6, dash=None, head=9):
        a = math.atan2(y2 - y1, x2 - x1); L = math.hypot(x2 - x1, y2 - y1)
        if L < head * 1.2: head = L / 1.2
        bx, by = x2 - head * 0.9 * math.cos(a), y2 - head * 0.9 * math.sin(a); s.line(x1, y1, bx, by, col, sw, dash, "butt" if L < 2 * head else "round")
        s.add(f'<polygon points="{x2:.1f},{y2:.1f} {x2 - head * math.cos(a - 0.44):.1f},{y2 - head * math.sin(a - 0.44):.1f} {x2 - head * math.cos(a + 0.44):.1f},{y2 - head * math.sin(a + 0.44):.1f}" fill="{col}"/>')
    def path_arrow(s, d, col, sw=2.6, dash=None):
        k = col.strip("#")
        if k not in s._mk: s._mk.add(k); s.o.insert(0, f'<defs><marker id="ah{k}" viewBox="0 0 10 10" refX="6" refY="5" markerUnits="userSpaceOnUse" markerWidth="12" markerHeight="12" orient="auto"><path d="M0 0 L10 5 L0 10 Z" fill="{col}"/></marker></defs>')
        s.add(f'<path d="{d}" stroke="{col}" stroke-width="{sw}" fill="none" stroke-linecap="round" stroke-linejoin="round" marker-end="url(#ah{k})"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    def dot(s, x, y, col, r=6, hollow=False, sw=2.2):
        s.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{"#fff" if hollow else col}" stroke="{col if hollow else "#fff"}" stroke-width="{sw}"/>')
    def diamond(s, x, y, col, r=6.5, hollow=False):
        s.add(f'<path d="M{x:.1f} {y - r:.1f} L{x + r:.1f} {y:.1f} L{x:.1f} {y + r:.1f} L{x - r:.1f} {y:.1f} Z" fill="{"#fff" if hollow else col}" stroke="{col if hollow else "#fff"}" stroke-width="2"/>')
    # ------------------------------------------------------------------ icons
    def robot(s, x, y, col, emblem="", sc=1.0, smile=True):
        s.add(f'<g transform="translate({x},{y}) scale({sc})">')
        s.add(f'<line x1="40" y1="10" x2="40" y2="1" stroke="{col}" stroke-width="3"/><circle cx="40" cy="1" r="4.5" fill="{col}"/>')
        s.add(f'<rect x="4" y="21" width="9" height="17" rx="3" fill="{col}"/><rect x="67" y="21" width="9" height="17" rx="3" fill="{col}"/>')
        s.add(f'<rect x="11" y="9" width="58" height="41" rx="15" fill="#fff" stroke="{col}" stroke-width="3"/><rect x="18" y="16" width="44" height="25" rx="10" fill="{C["visor"]}"/>')
        s.add(f'<ellipse cx="31" cy="27" rx="4.2" ry="5.2" fill="{C["eye"]}"/><ellipse cx="49" cy="27" rx="4.2" ry="5.2" fill="{C["eye"]}"/>')
        s.add(f'<path d="{"M34 35 Q40 39 46 35" if smile else "M34 37 Q40 33 46 37"}" stroke="{C["eye"]}" stroke-width="2" fill="none" stroke-linecap="round"/>')
        s.add(f'<rect x="34" y="49" width="12" height="6" fill="#C9D1D9"/><rect x="7" y="58" width="10" height="22" rx="5" fill="{col}" opacity="0.85"/><rect x="63" y="58" width="10" height="22" rx="5" fill="{col}" opacity="0.85"/>')
        s.add(f'<rect x="17" y="54" width="46" height="34" rx="11" fill="{col}"/><circle cx="40" cy="71" r="11" fill="#fff"/><g transform="translate(40,71)">{emblem}</g></g>')
    def bot(s, cx, cy, col, sc=1.0, smile=True):
        """robot head only, centred on (cx, cy): the mark of a model in a chart or a legend (about 30 x 26 units at sc = 1)"""
        s.add(f'<g transform="translate({cx - 15 * sc:.1f},{cy - 15 * sc:.1f}) scale({sc})">'
              f'<line x1="15" y1="5" x2="15" y2="1.5" stroke="{col}" stroke-width="1.8"/><circle cx="15" cy="1.6" r="2.2" fill="{col}"/>'
              f'<rect x="0" y="11" width="4" height="8" rx="1.5" fill="{col}"/><rect x="26" y="11" width="4" height="8" rx="1.5" fill="{col}"/>'
              f'<rect x="3" y="5" width="24" height="20" rx="7" fill="#fff" stroke="{col}" stroke-width="1.9"/><rect x="6.2" y="8.4" width="17.6" height="12" rx="4.8" fill="{C["visor"]}"/>'
              f'<ellipse cx="11.4" cy="13.4" rx="1.9" ry="2.4" fill="{C["eye"]}"/><ellipse cx="18.6" cy="13.4" rx="1.9" ry="2.4" fill="{C["eye"]}"/>'
              f'<path d="{"M12.4 17.4 Q15 19.2 17.6 17.4" if smile else "M12.4 18.4 Q15 16.8 17.6 18.4"}" stroke="{C["eye"]}" stroke-width="1" fill="none" stroke-linecap="round"/></g>')
    def cylinder(s, x, y, w, h, col, fill, sw=2.2):
        e = w * 0.16
        s.add(f'<path d="M{x} {y + e} L{x} {y + h - e} A{w / 2} {e} 0 0 0 {x + w} {y + h - e} L{x + w} {y + e}" fill="{fill}" stroke="{col}" stroke-width="{sw}"/>')
        s.add(f'<ellipse cx="{x + w / 2}" cy="{y + e}" rx="{w / 2}" ry="{e}" fill="#fff" stroke="{col}" stroke-width="{sw}"/>')
        for k in (0.42, 0.7): s.add(f'<path d="M{x} {y + h * k} A{w / 2} {e} 0 0 0 {x + w} {y + h * k}" fill="none" stroke="{col}" stroke-width="{sw * 0.62:.1f}" opacity="0.6"/>')
    def db(s, cx, cy, col, on=True, sc=1.0):
        """small database mark centred on (cx, cy), 18 x 22 units at sc = 1; filled when the cohort is used, an outline when it is not"""
        w, h = 18 * sc, 22 * sc; x, y = cx - w / 2, cy - h / 2; e = w * 0.17; f = col if on else "#fff"; st = col if on else C["line"]
        s.add(f'<path d="M{x:.1f} {y + e:.1f} L{x:.1f} {y + h - e:.1f} A{w / 2:.1f} {e:.1f} 0 0 0 {x + w:.1f} {y + h - e:.1f} L{x + w:.1f} {y + e:.1f}" fill="{f}" stroke="{st}" stroke-width="1.5"' + ("" if on else ' stroke-dasharray="2.5 2"') + "/>")
        s.add(f'<ellipse cx="{cx:.1f}" cy="{y + e:.1f}" rx="{w / 2:.1f}" ry="{e:.1f}" fill="{"#fff" if not on else col}" stroke="{st if not on else "#fff"}" stroke-width="{1.5 if not on else 1.2}"/>')
        if on: s.add(f'<path d="M{x:.1f} {y + h * 0.55:.1f} A{w / 2:.1f} {e:.1f} 0 0 0 {x + w:.1f} {y + h * 0.55:.1f}" fill="none" stroke="#fff" stroke-width="1.1" opacity="0.8"/>')
    def lock(s, cx, cy, col, sc=1.0):
        s.add(f'<g transform="translate({cx},{cy}) scale({sc})"><path d="M-8 -2 L-8 -9 A8 8 0 0 1 8 -9 L8 -2" fill="none" stroke="{col}" stroke-width="3.2"/>'
              f'<rect x="-12" y="-3" width="24" height="18" rx="4" fill="{col}"/><circle cx="0" cy="5" r="2.6" fill="#fff"/><rect x="-1" y="5" width="2" height="5" fill="#fff"/></g>')
    def globe(s, cx, cy, col, sc=1.0):
        s.add(f'<g transform="translate({cx},{cy}) scale({sc})" fill="none" stroke="{col}" stroke-width="2.2"><circle r="12" fill="#fff"/><ellipse rx="5.5" ry="12"/><line x1="-12" y1="0" x2="12" y2="0"/></g>')
    def capsule(s, cx, cy, sc=1.0, col=None):
        col = col or C["e"]
        s.add(f'<g transform="translate({cx},{cy}) rotate(-35) scale({sc})"><rect x="-18" y="-8" width="36" height="16" rx="8" fill="#fff" stroke="{col}" stroke-width="2"/><path d="M0 -8 L-10 -8 A8 8 0 0 0 -10 8 L0 8 Z" fill="{col}"/></g>')
    def dna(s, cx, cy, sc=1.0):
        g = f'<g transform="translate({cx},{cy}) scale({sc})">'
        p1 = " ".join(f'{"M" if i == 0 else "L"}{-16 + i * 2} {9 * math.sin(i * 0.39):.2f}' for i in range(17)); p2 = " ".join(f'{"M" if i == 0 else "L"}{-16 + i * 2} {-9 * math.sin(i * 0.39):.2f}' for i in range(17))
        g += f'<path d="{p1}" stroke="{C["q"]}" stroke-width="2.5" fill="none"/><path d="{p2}" stroke="{C["g"]}" stroke-width="2.5" fill="none"/>'
        for i in (2, 6, 10, 14): g += f'<line x1="{-16 + i * 2}" y1="{9 * math.sin(i * 0.39):.2f}" x2="{-16 + i * 2}" y2="{-9 * math.sin(i * 0.39):.2f}" stroke="{C["line"]}" stroke-width="1.6"/>'
        s.add(g + "</g>")
    def trend(s, cx, cy, sc=1.0, col=None):
        col = col or C["a"]
        s.add(f'<g transform="translate({cx - 17 * sc},{cy - 15 * sc}) scale({sc})" fill="none" stroke-linecap="round"><path d="M0 0 L0 30 L34 30" stroke="{C["ink2"]}" stroke-width="2.5"/><path d="M4 24 L13 16 L21 19 L32 5" stroke="{col}" stroke-width="3"/><circle cx="32" cy="5" r="3" fill="{col}"/></g>')
    def stack(s, cx, cy, n, cols, sc=1.0):
        """a fan of n question cards (one colour per family) centred on (cx, cy)"""
        w, h = 13 * sc, 17 * sc; st = min(7 * sc, 30 * sc / max(n - 1, 1)); x0 = cx - (w + st * (n - 1)) / 2
        for i in range(n): s.add(f'<rect x="{x0 + i * st:.1f}" y="{cy - h / 2 + (i % 2) * 1.2 * sc:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{2.6 * sc:.1f}" fill="{cols[i % len(cols)]}" stroke="#fff" stroke-width="1.3"/>')
    def qcard(s, cx, cy, col, sc=1.0):
        """one question card with two option lines"""
        s.add(f'<g transform="translate({cx - 9 * sc:.1f},{cy - 11 * sc:.1f}) scale({sc})"><rect width="18" height="22" rx="3.5" fill="#fff" stroke="{col}" stroke-width="1.8"/><line x1="4" y1="6.5" x2="14" y2="6.5" stroke="{col}" stroke-width="1.8" stroke-linecap="round"/>'
              f'<circle cx="5" cy="12" r="1.5" fill="{col}"/><line x1="8.5" y1="12" x2="14" y2="12" stroke="{C["line"]}" stroke-width="1.5" stroke-linecap="round"/><circle cx="5" cy="17" r="1.5" fill="{col}"/><line x1="8.5" y1="17" x2="14" y2="17" stroke="{C["line"]}" stroke-width="1.5" stroke-linecap="round"/></g>')
    # ------------------------------------------------------------------ output
    def svg(s): return f'<svg xmlns="http://www.w3.org/2000/svg" width="{s.w}" height="{s.h}" viewBox="0 0 {s.w} {s.h}"><rect width="{s.w}" height="{s.h}" fill="#fff"/>' + "\n".join(s.o) + "</svg>"
    def save(s, base, png, zoom=1.6, name=""):
        s.check(name or os.path.basename(base)); open(base + ".svg", "w").write(s.svg())
        subprocess.run(["rsvg-convert", "-f", "pdf", "-o", base + ".pdf", base + ".svg"], check=True); subprocess.run(["rsvg-convert", "-z", str(zoom), "-o", png, base + ".svg"], check=True)
EM_S = f'<path d="M-7 -2 L0 -6 L7 -2 L0 2 Z" fill="{C["a"]}"/><path d="M-4 0 L-4 4 Q0 7 4 4 L4 0" fill="none" stroke="{C["a"]}" stroke-width="1.8"/><line x1="7" y1="-2" x2="7" y2="4" stroke="{C["a"]}" stroke-width="1.6"/>'
EM_Q = f'<text x="0" y="6.5" font-family="{FONT}" font-size="18" font-weight="bold" fill="{C["mute"]}" text-anchor="middle">?</text>'
EM_G = f'<path d="M0 -8 L7 -5 L7 1 Q7 6 0 9 Q-7 6 -7 1 L-7 -5 Z" fill="{C["g"]}"/><path d="M-3 0 L-1 3 L4 -3" stroke="#fff" stroke-width="2" fill="none"/>'
def kind_of(d, lo=None, hi=None):
    """colour rule of every signed difference: green / red only when the 95% interval excludes zero, grey when it includes zero, plain bold when no interval exists"""
    if lo is None or hi is None: return "plain"
    return "up" if lo > 0 else "down" if hi < 0 else "flat"
