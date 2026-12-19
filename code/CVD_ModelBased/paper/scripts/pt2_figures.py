#!/usr/bin/env python3
"""Figures of the post-training paper and of the project site, drawn from generated/pt2.json (no number typed by hand).
Each figure is drawn once and emitted four ways:
  paper   English labels, literal light colours  -> <paper dir>/figures/pt2_<name>.svg and .pdf (rsvg-convert)
  site    Chinese labels, colours as CSS classes (the page defines them for light and dark), hover text in data-tip -> <paper dir>/generated/site_figs.json
  site_en the same with English labels -> <paper dir>/generated/site_figs_en.json
  zhprev  Chinese labels, literal colours        -> <paper dir>/figures/preview/<name>_zh.png (layout check only)
Usage: python pt2_figures.py <paper dir>"""
import json, sys, os, subprocess, math, re
P = sys.argv[1].rstrip("/"); N = json.load(open(P + "/generated/pt2.json")); F = json.load(open(P + "/generated/pt2_fmt.json"))
HEX = dict(surface="#ffffff", plane="#f9f9f9", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2", s1="#257de0", s2="#f47230", s3="#00b894", mute="#a3a3a3", tint1="#eaf2fd", tint2="#fdefe6", tint3="#e2f6f1", box="#ffffff", none="none")
ENM = ("paper", "site_en"); SITEM = ("site", "site_en")
def esc(t): return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
class Fig:
    def __init__(s, w, h, mode, en, zh): s.w, s.h, s.mode, s.o = w, h, mode, []; s.en = mode in ("paper", "site_en"); s.site = mode in ("site", "site_en"); s.label = en if s.en else zh
    def T(s, en, zh): return en if s.en else zh
    def paint(s, fill, stroke=None):
        if s.site: return 'class="' + " ".join([f"f-{fill or 'none'}"] + ([f"s-{stroke}"] if stroke else [])) + '"'
        return f'fill="{HEX[fill or "none"]}"' + (f' stroke="{HEX[stroke]}"' if stroke else "")
    def tip(s, t): return f' data-tip="{esc(t)}" tabindex="0"' if (t and s.site) else ""
    def rect(s, x, y, w, h, fill="box", stroke="axis", rx=6, sw=1, dash=None, tip=None): s.o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" {s.paint(fill, stroke)}' + (f' stroke-width="{sw}"' if stroke else "") + (f' stroke-dasharray="{dash}"' if dash else "") + s.tip(tip) + "/>")
    def line(s, x1, y1, x2, y2, stroke="grid", sw=1, dash=None): s.o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" {s.paint(None, stroke)} stroke-width="{sw}" stroke-linecap="round"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    def poly(s, pts, stroke, sw=2, dash=None): s.o.append('<polyline points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in pts) + f'" {s.paint(None, stroke)} stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    def dot(s, x, y, fill, r=4.5, tip=None, hollow=False):
        s.o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" {s.paint("surface" if hollow else fill, fill if hollow else "surface")} stroke-width="2"/>')
        if tip and s.site: s.o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="12" class="hit"{s.tip(tip)}/>')
    def text(s, x, y, t, size=12, fill="ink", anchor="start", weight=None): s.o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" {s.paint(fill)}' + (f' font-weight="{weight}"' if weight else "") + f'>{esc(t)}</text>')
    def arrow(s, x1, y1, x2, y2, stroke="ink2", dash=None, sw=1.4, both=False):
        a = math.atan2(y2 - y1, x2 - x1); h = 7
        def head(x, y, a): return f'<polygon points="{x:.1f},{y:.1f} {x - h * math.cos(a - 0.42):.1f},{y - h * math.sin(a - 0.42):.1f} {x - h * math.cos(a + 0.42):.1f},{y - h * math.sin(a + 0.42):.1f}" {s.paint(stroke)}/>'
        s.line(x1 + (4 * math.cos(a) if both else 0), y1 + (4 * math.sin(a) if both else 0), x2 - 4 * math.cos(a), y2 - 4 * math.sin(a), stroke, sw, dash); s.o.append(head(x2, y2, a))
        if both: s.o.append(head(x1, y1, a + math.pi))
    def svg(s):
        if s.site: return f'<svg viewBox="0 0 {s.w} {s.h}" width="{s.w}" height="{s.h}" role="img" aria-label="{esc(s.label)}" class="fig">' + "".join(s.o) + "</svg>"
        fam = "Helvetica, Arial, Nimbus Sans, sans-serif" if s.mode == "paper" else "Noto Sans SC, sans-serif"
        return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {s.w} {s.h}" width="{s.w}" height="{s.h}" font-family="{fam}"><rect width="{s.w}" height="{s.h}" fill="#ffffff"/>' + "".join(s.o) + "</svg>"
def yaxis(f, x0, x1, y0, y1, lo, hi, ticks, fs=11):
    Y = lambda v: y1 - (v - lo) / (hi - lo) * (y1 - y0)
    for t in ticks: f.line(x0, Y(t), x1, Y(t), "grid"); f.text(x0 - 6, Y(t) + 4, f"{t:g}", fs, "ink2", "end")
    return Y
def legend(f, x, y, items, fs=11.5, gap=18):
    for kind, col, lab in items:
        if kind == "line": f.line(x, y - 4, x + 16, y - 4, col, 2)
        elif kind == "dash": f.line(x, y - 4, x + 16, y - 4, col, 1.5, "4 3")
        elif kind == "hollow": f.dot(x + 8, y - 4, col, 4, hollow=True)
        elif kind == "tick": f.line(x + 8, y - 10, x + 8, y + 2, col, 2)
        else: f.dot(x + 8, y - 4, col, 4)
        f.text(x + 22, y, lab, fs, "ink2"); x += 22 + tw(lab, fs) + gap
def tw(t, fs): return sum(fs * (1.0 if ord(c) > 0x2e80 else 0.56) for c in str(t))

# ------------------------------------------------------------------ F1 pipeline
def pipeline(mode):
    f = Fig(760, 356, mode, "Pipeline: individual-level cohort to gated effect table to five question designs to two-stage post-training, evaluated closed-book on unseen entities", "流程：个体级队列 → 审查后的效应表 → 五种题型 → 两阶段后训练 → 在没见过的实体上闭卷评测"); T = f.T
    def box(x, w, head, y=34, h=178, tint="tint1"):
        f.rect(x, y, w, h); f.rect(x, y, w, 26, tint, None, 6); f.rect(x, y + 14, w, 12, tint, None, 0); f.line(x, y + 26, x + w, y + 26, "axis"); f.text(x + w / 2, y + 18, head, 12.5, "ink", "middle", 600)
    # A cohort (x 10-138)
    box(10, 128, T("Cohort records", "个体级队列"))
    f.text(74, 80, "UK Biobank", 12, "ink", "middle"); f.text(74, 95, T("(MIMIC-IV: second cohort)", "（MIMIC-IV：第二队列）"), 9.8, "ink2", "middle")
    for i, (a_, b_) in enumerate((("D", T("discovery", "发现区")), ("H1", T("held out", "留出区")), ("H2", T("held out", "留出区")))):
        y = 108 + i * 30; f.rect(22, y, 104, 24, "tint1" if i == 0 else "plane", "axis", 4); f.text(32, y + 16, a_, 11.5, "ink", "start", 600); f.text(118, y + 16, b_, 10.5, "ink2", "end")
    f.text(74, 207, T("three disjoint regions", "三个互不重叠的人群"), 10, "ink2", "middle")
    # privacy boundary
    f.line(154, 14, 154, 250, "ink2", 1.2, "5 4"); f.text(160, 22, T("individual records stay on the left; only gated aggregates cross this line", "个体记录留在左边；只有通过审查的汇总量可以越过这条线"), 10.5, "ink2")
    f.arrow(138, 123, 170, 123)
    # B effect table (x 170-310)
    box(170, 140, T("Effect table", "效应表"))
    for i, t in enumerate((T("one cell = one effect", "一格 = 一个效应"), T("(entity → target)", "（实体 → 目标）"), T("estimate ± SE", "估计值 ± 标准误"), T("in each of D, H1, H2", "D、H1、H2 各算一份"))): f.text(240, 79 + i * 14.5, t, 11 if i == 0 else 10.5, "ink" if i == 0 else "ink2", "middle")
    f.rect(182, 134, 116, 70, "plane", "axis", 4); f.text(240, 150, T("answer key", "标准答案"), 11, "ink", "middle", 600)
    for i, t in enumerate((T("H1, H2 agree → kept", "H1、H2 一致 → 保留"), T("near zero → 'none'", "紧贴零 → 无差别"), T("unclear → dropped", "不确定 → 丢弃"))): f.text(240, 165 + i * 14, t, 10, "ink2", "middle")
    f.arrow(310, 123, 356, 123); f.text(332, 115, T("templates", "模板"), 9.5, "ink2", "middle")
    # C question designs (x 356-528)
    box(356, 172, T("Varied question designs", "多样的出题"), tint="tint3")
    for i, (a_, b_) in enumerate(((T("comparison", "比较"), T("A or B stronger?", "哪个更强？")), (T("single effect", "单效应"), T("up or down?", "升、降、多大？")), (T("number", "数值"), T("what is the ratio?", "比值是多少？")), (T("list", "列表"), T("top three of ten", "十个里最强的三个")), (T("multi-fact", "多事实"), T("which fits all?", "谁符合全部发现？")))):
        y = 67 + i * 28.5; f.rect(366, y, 152, 23, "tint3", None, 4); f.text(373, y + 15.5, a_, 11, "ink", "start", 600); f.text(512, y + 15.5, b_, 9.8, "ink2", "end")
    f.arrow(528, 123, 574, 123); f.text(550, 106, T("training", "只用训练"), 9.5, "ink2", "middle"); f.text(550, 117, T("entities", "实体"), 9.5, "ink2", "middle")
    # D training (x 574-750)
    box(574, 176, T("Two-stage post-training", "两阶段后训练"), tint="tint2")
    f.rect(584, 70, 156, 56, "box", "s1", 5, 1.5); f.text(593, 88, T("Stage 1 · SFT", "阶段一 · SFT"), 11.5, "ink", "start", 600); f.text(593, 103, T("all designs, mixed", "所有题型混在一起"), 10.5, "ink2"); f.text(593, 117, T("→ learns the facts", "→ 学到事实"), 10.5, "ink2")
    f.arrow(662, 127, 662, 143)
    f.rect(584, 144, 156, 56, "box", "s2", 5, 1.5); f.text(593, 162, T("Stage 2 · RL", "阶段二 · RL"), 11.5, "ink", "start", 600); f.text(593, 177, T("graded reward on numbers", "数值题上的分级奖励"), 10.2, "ink2"); f.text(593, 191, T("→ sharpens ordering", "→ 把大小排序再提一步"), 10.5, "ink2")
    # entity split bar under B..C
    x0, x1 = 170, 528; tot = N["countEntN"]; x = x0
    for k, lab, col in (("countEntTrainN", T("training entities", "个训练实体"), "tint1"), ("countEntValN", T("validation", "验证"), "plane"), ("countEntTestN", T("test", "测试"), "tint2")):
        w = (x1 - x0) * N[k] / tot; f.rect(x, 224, w - 2, 20, col, "axis", 3); f.text(x + (w - 2) / 2, 238, f"{int(N[k])} " + lab, 9.8, "ink", "middle"); x += w
    f.text(536, 238, T("split by entity", "先按实体划分"), 10, "ink2")
    # evaluation band
    f.rect(10, 264, 740, 84, "box", "axis"); f.text(24, 285, T("Closed-book evaluation: no data, tools or passages at inference time", "闭卷评测：作答时没有数据、工具和参考材料"), 12, "ink", "start", 600)
    for i, (a_, b_) in enumerate(((T("unseen entities", "没见过的实体"), T("conditions, drugs, variants", "疾病、药物、变异")), (T("second cohort", "第二个队列"), T("MIMIC-IV hospital records", "MIMIC-IV 住院记录")), (T("unseen question forms", "没练过的题型"), T("two-number, multi-fact", "由两个数推比较、多事实")), (T("references", "对照基准"), T("chance, entity-blind statistics", "随机、不看实体的统计基准")))):
        x = 24 + i * 180; f.rect(x, 296, 172, 42, "plane", None, 5); f.text(x + 10, 313, a_, 11.5, "ink", "start", 600); f.text(x + 10, 328, b_, 10, "ink2")
    f.arrow(662, 212, 662, 264); f.text(670, 241, T("closed book", "闭卷作答"), 10, "ink2")
    return f

# ------------------------------------------------------------------ F2 slope: untrained -> SFT, three backbones, four test sets
def slope(mode):
    f = Fig(760, 262, mode, "Forced-choice accuracy before and after supervised post-training for three backbones on four test sets of unseen entities", "三个底座模型在四套没见过实体的测试题上，训练前后的二选一准确率"); T = f.T
    sets = (("UkbW", T("UK Biobank · one entity, two targets", "UK Biobank · 同实体比两个目标")), ("UkbX", T("UK Biobank · one target, two entities", "UK Biobank · 同目标比两个实体")), ("MimW", T("MIMIC-IV · one entity, two targets", "MIMIC-IV · 同实体比两个目标")), ("MimX", T("MIMIC-IV · one target, two entities", "MIMIC-IV · 同目标比两个实体")))
    mods = (("Seven", "Qwen2.5-7B", "s1"), ("Fourteen", "Qwen2.5-14B", "s2"), ("Qthree", "Qwen3-14B", "s3"))
    legend(f, 44, 18, [("line", c, n) for _, n, c in mods] + [("dash", "ink2", T("chance (50)", "随机水平（50）"))])
    for i, (sk, sn) in enumerate(sets):
        x0 = 44 + i * 180; x1 = x0 + 150; Y = yaxis(f, x0, x1, 52, 216, 50, 95, (50, 60, 70, 80, 90)) if i == 0 else (lambda v: 216 - (v - 50) / 45 * 164)
        if i: [f.line(x0, Y(t), x1, Y(t), "grid") for t in (50, 60, 70, 80, 90)]
        f.line(x0, Y(50), x1, Y(50), "ink2", 1.2, "4 3"); xa, xb = x0 + 34, x1 - 34
        if f"fcRule{sk}" in N:   # one-entity form: a rule that ignores the entity (the target whose effect is typically larger over the training entities)
            r = N[f"fcRule{sk}"]; f.line(x0, Y(r), xb + 6 if r > 75 else x1, Y(r), "ink", 1.2, "1.5 3"); f.text(x0 + 3 if r > 75 else x1 - 3, Y(r) - 5, f"{T('target rule', '目标规则')} {r:.1f}", 10, "ink2", "start" if r > 75 else "end")
        f.text((x0 + x1) / 2, 42, sn, 10 if mode in ENM else 10.5, "ink", "middle", 600); f.text(xa, 234, T("untrained", "未训练"), 10.5, "ink2", "middle"); f.text(xb, 234, T("after SFT", "SFT 之后"), 10.5, "ink2", "middle")
        for mk, mn, c in mods:
            a, b = N[f"fcBase{mk}{sk}"], N[f"fcSft{mk}{sk}"]; f.poly([(xa, Y(a)), (xb, Y(b))], c)
        for mk, mn, c in mods:
            a, b = N[f"fcBase{mk}{sk}"], N[f"fcSft{mk}{sk}"]; g = N[f"fcGain{mk}{sk}"]; lo, hi = N[f"fcGain{mk}{sk}Lo"], N[f"fcGain{mk}{sk}Hi"]
            f.dot(xa, Y(a), c, tip=f"{mn} · {T('untrained', '未训练')}: {a:.1f}"); f.dot(xb, Y(b), c, tip=T(f"{mn} · SFT: {b:.1f} ({g:+.1f}, 95% interval {lo:+.1f} to {hi:+.1f})", f"{mn} · SFT: {b:.1f}（{g:+.1f}，95% 区间 {lo:+.1f} 到 {hi:+.1f}）"))
        a, b = N[f"fcBaseSeven{sk}"], N[f"fcSftSeven{sk}"]; f.text(xa - 9, Y(a) + 4, f"{a:.1f}", 11, "ink", "end"); f.text(xb + 9, Y(b) + 4 + (7 if N[f"fcSftQthree{sk}"] > b and N[f"fcSftQthree{sk}"] - b < 4 else 0), f"{b:.1f}", 11, "ink", "start", 600)
    f.text(44, 254, T("Labelled values: Qwen2.5-7B; questions whose true answer is a direction. Dotted line: a rule that ignores the entity (it exists only when two targets are compared).", "图中数字为 Qwen2.5-7B；只算真实答案有方向的题。点线：不看实体的规则（只有比较两个目标时才存在）。"), 10, "ink2")
    return f

# ------------------------------------------------------------------ F3 variety
def variety(mode):
    f = Fig(760, 300, mode, "Question variety: accuracy on unseen entities against the number of question families and against the number of training questions", "题目多样性：没见过实体上的准确率，随题目家族数和训练题数的变化"); T = f.T; lo, hi = 64, 90
    # panel a: number of families at 1,800 questions
    x0, x1 = 44, 356; Y = yaxis(f, x0, x1, 40, 240, lo, hi, (65, 70, 75, 80, 85, 90)); f.text(x0, 22, T("(a) Same budget (1,800 questions), more families", "(a) 题量相同（1,800 题），家族数增加"), 12, "ink", "start", 600)
    xs = {1: x0 + 45, 2: x0 + 125, 3: x0 + 205, 7: x0 + 285}; arms = {1: [("OneCD", "C2D"), ("OneCB", "C2B"), ("OneBC", "B2C")], 2: [("TwoCDCB", "C2D+C2B"), ("TwoCDBC", "C2D+B2C"), ("TwoCBBC", "C2B+B2C")], 3: [("Threedis", "C2D+C2B+B2C")], 7: [("Sevenall", T("all seven", "全部七个"))]}
    f.line(x0, Y(N["divbase"]), x1, Y(N["divbase"]), "ink2", 1.2, "4 3"); f.text(x1 - 4, Y(N["divbase"]) - 5, T("untrained", "未训练") + f" {N['divbase']:.1f}", 10.5, "ink2", "end")
    means = {k: sum(N["div" + a] for a, _ in v) / len(v) for k, v in arms.items()}; f.poly([(xs[k], Y(means[k])) for k in (1, 2, 3, 7)], "s1")
    for k, v in arms.items():
        for j, (a, nm) in enumerate(v):
            if len(v) > 1: f.dot(xs[k] - 12 - j * 9, Y(N["div" + a]), "mute", 3.5, tip=f"{nm}: {N['div' + a]:.1f}")
        f.dot(xs[k], Y(means[k]), "s1", 5, tip=(T("mean of three compositions", "三种组合的平均") if len(v) > 1 else v[0][1]) + f": {means[k]:.1f}"); f.text(xs[k] + (10 if len(v) > 1 else 0), Y(means[k]) + (17 if len(v) > 1 else -11), f"{means[k]:.1f}", 11.5, "ink", "start" if len(v) > 1 else "middle", 600); f.text(xs[k], 258, str(k), 11, "ink2", "middle")
    f.text(xs[1] - 12, Y(N["divOneBC"]) - 9, T("B2C only", "只有 B2C"), 9.5, "ink2", "middle"); f.text((x0 + x1) / 2, 276, T("number of question families in training", "训练里的题目家族数"), 11, "ink2", "middle")
    legend(f, x0 + 4, 294, [("dot", "s1", T("mean", "平均")), ("dot", "mute", T("one composition", "单个组合"))], 10.5)
    # panel b: number of questions (log x)
    x0, x1 = 428, 742; Y = yaxis(f, x0, x1, 40, 240, lo, hi, (65, 70, 75, 80, 85, 90)); f.text(x0, 22, T("(b) More questions of one family do not help", "(b) 同一家族的题再多也没用"), 12, "ink", "start", 600)
    X = lambda n: x0 + 22 + (math.log(n) - math.log(400)) / (math.log(5600) - math.log(400)) * (x1 - x0 - 44)
    for n in (500, 1000, 2000, 5000): f.line(X(n), 240, X(n), 244, "axis"); f.text(X(n), 258, f"{n:,}", 10.5, "ink2", "middle")
    f.line(x0, Y(N["divbase"]), x1, Y(N["divbase"]), "ink2", 1.2, "4 3")
    ser = ((T("seven families", "七个家族"), "s1", [("countDivNsmallN", "divNsmall"), ("countDivNmidN", "divNmid"), ("countVarietyN", "divSevenall"), ("countDivNlargeN", "divNlarge")]), (T("C2D only", "只有 C2D"), "s2", [("countVarietyN", "divOneCD"), ("countDivOneCDbigN", "divOneCDbig")]), (T("B2C only", "只有 B2C"), "s3", [("countVarietyN", "divOneBC"), ("countDivOneBCbigN", "divOneBCbig")]))
    for nm, c, pts in ser: f.poly([(X(N[a]), Y(N[b])) for a, b in pts], c)
    for nm, c, pts in ser:
        for a, b in pts: f.dot(X(N[a]), Y(N[b]), c, tip=f"{nm} · {int(N[a]):,} {T('questions', '题')}: {N[b]:.1f}")
        a, b = pts[-1]; f.text(X(N[a]) + (9 if c != "s1" else 0), Y(N[b]) + (4 if c != "s1" else -10), f"{N[b]:.1f}", 11.5, "ink", "start" if c != "s1" else "middle", 600)
    f.text(X(N["countDivNsmallN"]), Y(N["divNsmall"]) + 18, f"{N['divNsmall']:.1f}", 11.5, "ink", "middle", 600)
    f.text((x0 + x1) / 2, 276, T("number of training questions (log scale)", "训练题数（对数刻度）"), 11, "ink2", "middle"); legend(f, x0 + 4, 294, [("line", c, nm) for nm, c, _ in ser], 10.5)
    return f

# ------------------------------------------------------------------ F4 dumbbell: every question design, untrained -> all-designs model, with its reference
def gains(mode):
    T0 = (lambda en, zh: en) if mode in ENM else (lambda en, zh: zh)
    rows = [(T0("Comparison · UKB, two targets", "比较 · UKB 同实体"), "fcBaseSevenUkbW", "fcAlldUkbW", N["fcRuleUkbW"], T0("target rule", "目标规则")), (T0("Comparison · UKB, two entities", "比较 · UKB 同目标"), "fcBaseSevenUkbX", "fcAlldUkbX", 50.0, T0("chance", "随机")),
            (T0("Comparison · MIMIC, two targets", "比较 · MIMIC 同实体"), "fcBaseSevenMimW", "fcAlldMimW", N["fcRuleMimW"], T0("target rule", "目标规则")), (T0("Comparison · MIMIC, two entities", "比较 · MIMIC 同目标"), "fcBaseSevenMimX", "fcAlldMimX", 50.0, T0("chance", "随机")),
            (T0("Single effect (3 options)", "单效应（三选一）"), "effBase", "effAlld", N["effRefTarget"], T0("target statistics", "目标统计基准")), (T0("Number (graded score)", "数值（分级得分）"), "numBase", "numAlld", N["numRef"], T0("typical value", "典型值")),
            (T0("Top-three list (score)", "十选三列表（得分）"), "listBase", "listAlld", N["listRef"], T0("typical value", "典型值")), (T0("Comparison from two numbers", "由两个数推出比较"), "drvBaseW", "drvAlldW", N["drvRefW"], T0("typical value", "典型值")),
            (T0("Multi-fact, direct answer", "多事实（直接作答）"), "matchDirectBase", "matchDirectAlld", N["matchChance"], T0("chance", "随机"))]
    f = Fig(430, 46 + 30 * len(rows) + 44, mode, "Score of every question design before and after post-training with one all-designs model, with the entity-blind reference of each design", "每种题型在训练前后的得分（同一个全题型模型），以及每种题型各自的“不看实体”基准"); T = f.T
    xl, xr = 176, 388; X = lambda v: xl + (v - 20) / 80 * (xr - xl); top = 40
    legend(f, 8, 16, [("hollow", "mute", T("untrained", "未训练")), ("dot", "s1", T("post-trained", "后训练之后")), ("tick", "ink", T("reference", "基准"))], 11, 14)
    for t in (20, 40, 60, 80, 100): f.line(X(t), top - 6, X(t), top + 30 * len(rows) - 8, "grid"); f.text(X(t), top + 30 * len(rows) + 8, str(t), 10.5, "ink2", "middle")
    for i, (lab, a, b, ref, rn) in enumerate(rows):
        y = top + 30 * i + 6; va, vb = N[a], N[b]; f.text(xl - 12, y + 4, lab, 10.6 if mode in ENM else 11, "ink", "end"); f.line(X(va), y, X(vb), y, "s1", 2); f.line(X(ref), y - 8, X(ref), y + 8, "ink", 2)
        if mode in SITEM: f.o.append(f'<rect x="{X(ref) - 8:.1f}" y="{y - 11}" width="16" height="22" class="hit"{f.tip(f"{rn}: {ref:.1f}")}/>')
        f.dot(X(va), y, "mute", 4.5, tip=f"{T('untrained', '未训练')}: {va:.1f}", hollow=True); f.dot(X(vb), y, "s1", 5, tip=f"{T('post-trained', '后训练之后')}: {vb:.1f} ({vb - va:+.1f})"); f.text(X(vb) + 9, y + 4, f"{vb - va:+.1f}", 11, "ink", "start", 600)
    f.text(xl, top + 30 * len(rows) + 26, T("score (0-100); every row has its own reference", "得分（0–100）；每一行有自己的基准"), 10.5, "ink2")
    return f

# ------------------------------------------------------------------ F5 RL: start -> supervised continuation vs RL, every run
def rl(mode):
    f = Fig(430, 312, mode, "Ordering accuracy of the number model: start, four supervised continuations and five RL runs, on test and validation entities", "数值模型的排序正确率：起点、4 次监督续训、5 次 RL，在测试实体和验证实体上"); T = f.T; lo, hi = 83, 93
    x0, x1 = 40, 422; Y = yaxis(f, x0, x1, 46, 246, lo, hi, (84, 86, 88, 90, 92)); legend(f, x0, 16, [("hollow", "mute", T("start (SFT)", "起点（SFT）")), ("dot", "s1", T("supervised continuation", "监督续训")), ("dot", "s2", "RL")], 11, 12)
    grp = (("TestW", T("test", "测试实体"), T("two targets", "同实体")), ("TestX", T("test", "测试实体"), T("two entities", "同目标")), ("ValW", T("validation", "验证实体"), T("two targets", "同实体")), ("ValX", T("validation", "验证实体"), T("two entities", "同目标")))
    for i, (g, a, b) in enumerate(grp):
        cx = x0 + 50 + i * 94; st = N[f"rlTop{g}Start"]; f.dot(cx - 24, Y(st), "mute", 4.5, tip=f"{T('start', '起点')}: {st:.1f}", hollow=True)
        for j, s_ in enumerate("abc"): v = N[f"rlTop{g}Sup{s_}"]; f.dot(cx + (j - 1) * 5, Y(v), "s1", 4, tip=f"{T('supervised run', '监督续训')} {j + 1}: {v:.1f}")
        for j, s_ in enumerate("abc"): v = N[f"rlTop{g}Rl{s_}"]; f.dot(cx + 26 + (j - 1) * 5, Y(v), "s2", 4, tip=f"RL {j + 1}: {v:.1f}")
        d = N[f"rlTop{g}Diff"]; f.text(cx + 2, Y(max(N[f"rlTop{g}RlMax"], N[f"rlTop{g}SupMax"])) - 14, f"{d:+.2f}", 12, "ink", "middle", 600); f.text(cx + 2, 264, a, 11, "ink", "middle"); f.text(cx + 2, 278, b, 10.5, "ink2", "middle")
        dl, dh, yt = N["rlTop" + g + "DiffLo"], N["rlTop" + g + "DiffHi"], Y(max(N["rlTop" + g + "RlMax"], N["rlTop" + g + "SupMax"])) - 28
        if mode in SITEM: f.o.append('<rect x="%d" y="%.1f" width="64" height="18" class="hit"%s/>' % (cx - 30, yt, f.tip(T("RL − supervised: %+.2f (95%% interval %+.2f to %+.2f)", "RL − 监督续训: %+.2f（95%% 区间 %+.2f 到 %+.2f）") % (d, dl, dh))))
    f.text(x0, 302, T("Bold: RL minus supervised continuation (mean of runs). Axis starts at 83.", "粗体数字：RL 减监督续训（各次平均）。纵轴从 83 起。"), 10.5, "ink2")
    return f

# ------------------------------------------------------------------ F6 multi-fact questions by number of candidates
def match(mode):
    f = Fig(430, 300, mode, "Multi-fact questions: accuracy against the number of candidate conditions for chance, direct answer, check-then-answer and combining the model's own single facts", "多事实题：候选疾病数增加时，随机、直接作答、先核对再作答、以及把模型自己会的单个事实组合起来的正确率"); T = f.T
    x0, x1 = 40, 372; Y = yaxis(f, x0, x1, 62, 246, 0, 100, (0, 20, 40, 60, 80, 100)); xs = {"Two": x0 + 40, "Three": x0 + 124, "Four": x0 + 208, "Six": x0 + 292}
    ser = ((T("combine own single facts", "把自己会的单个事实组合起来"), "Ceiling", "s3"), (T("check, then answer", "先逐条核对再作答"), "Check", "s2"), (T("direct answer", "直接作答"), "Direct", "s1"))
    legend(f, x0, 16, [("line", c, nm) for nm, _, c in ser[:2]], 11, 12); legend(f, x0, 34, [("line", ser[2][2], ser[2][0]), ("dash", "ink2", T("chance", "随机水平"))], 11, 12)
    f.poly([(xs[m], Y(N[f"matchM{m}Chance"])) for m in xs], "ink2", 1.3, "4 3")
    for nm, k, c in ser: f.poly([(xs[m], Y(N[f"matchM{m}{k}"])) for m in xs], c)
    for nm, k, c in ser:
        for m, n in zip(xs, (2, 3, 4, 6)): f.dot(xs[m], Y(N[f"matchM{m}{k}"]), c, tip=f"{nm} · {n} {T('candidates', '个候选')}: {N[f'matchM{m}{k}']:.1f}")
        f.text(xs["Six"] + 10, Y(N[f"matchMSix{k}"]) + 4, f"{N[f'matchMSix{k}']:.1f}", 11.5, "ink", "start", 600); f.text(xs["Two"] - 10, Y(N[f"matchMTwo{k}"]) + 4, f"{N[f'matchMTwo{k}']:.1f}", 11.5, "ink", "end")
    f.text(xs["Six"] + 10, Y(N["matchMSixChance"]) + 4, f"{N['matchMSixChance']:.1f}", 11, "ink2", "start")
    for m, n in zip(xs, (2, 3, 4, 6)): f.text(xs[m], 264, str(n), 11, "ink2", "middle")
    f.text((x0 + x1) / 2, 284, T("number of candidate conditions", "候选疾病数"), 11, "ink2", "middle")
    return f

# ------------------------------------------------------------------ F7 KG potential: the measured route and the route to be tested
def kg(mode):
    f = Fig(760, 392, mode, "Two routes to the same post-trained model: from individual-level data (measured) and from a knowledge graph of summary statistics (to be tested), with the three equivalence checks", "通向同一个后训练模型的两条路：从个体级数据出发（已测到）和从组里带汇总统计量的知识图谱出发（待验证），以及三项等价性检验"); T = f.T
    cols = ((10, 136), (176, 124), (330, 124), (484, 118), (632, 118)); y1, y2, h = 44, 258, 82
    def box(i, y, head, lines, dash=None, stroke="axis", tint=None):
        x, w = cols[i]; f.rect(x, y, w, h, tint or "box", stroke, 6, 1.5 if stroke != "axis" else 1, dash); f.text(x + w / 2, y + 22, head, 12, "ink", "middle", 600)
        for j, t in enumerate(lines): f.text(x + w / 2, y + 40 + j * 15, t, 10.5, "ink2", "middle")
    f.text(10, 22, T("Route A: measured in this work", "路线 A：本工作已经测到"), 12.5, "ink", "start", 600); f.text(48, y2 - 14, T("Route B: to be tested", "路线 B：待验证"), 12.5, "ink", "start", 600)
    box(0, y1, T("Individual-level data", "个体级数据"), ("UK Biobank", T("access-controlled", "需审批，不能外传")), tint="tint1")
    box(1, y1, T("Effect table", "效应表"), (T("estimate ± SE", "估计值 ± 标准误"), T("per cohort region", "分人群区域")))
    box(2, y1, T("Questions", "出题"), (T("five designs", "五种题型"), T("verified answer key", "答案经留出区核对")))
    box(3, y1, T("Post-training", "后训练"), ("SFT → RL",))
    box(4, y1, T("Measured gain", "没见过实体上的提升"), (f"{F['fcBaseSevenUkbW']} → {F['fcSftSevenUkbW']}", T("unseen entities,", "二选一，"), T("chance 50", "随机 50")), stroke="s1")
    for i in range(4): f.arrow(cols[i][0] + cols[i][1], y1 + h / 2, cols[i + 1][0], y1 + h / 2)
    box(0, y2, T("The group's KG", "知识图谱"), (T("edges carry estimate,", "边上带估计值、"), T("SE and sample size", "标准误、样本量")), tint="tint3")
    box(2, y2, T("Questions from KG", "只用 KG 出题"), (T("same templates", "同一套模板"), T("edge = one cell", "一条边 = 一格效应")), dash="5 4")
    box(3, y2, T("Post-training", "后训练"), (T("same recipe", "同样的配方"),), dash="5 4")
    box(4, y2, T("Gain = ?", "提升 = ？"), (T("same test questions", "同一套测试题"),), dash="5 4")
    f.arrow(cols[0][0] + cols[0][1], y2 + h / 2, cols[2][0], y2 + h / 2, dash="5 4"); f.arrow(cols[2][0] + cols[2][1], y2 + h / 2, cols[3][0], y2 + h / 2, dash="5 4"); f.arrow(cols[3][0] + cols[3][1], y2 + h / 2, cols[4][0], y2 + h / 2, dash="5 4")
    f.arrow(28, y1 + h, 28, y2); f.text(38, 172, T("summarised into the KG", "汇总进 KG"), 10.5, "ink2"); f.text(38, 186, T("(already built)", "（已经建好）"), 10.5, "ink2")
    for n, i, a_, b_, side in (("1", 1, T("coverage", "覆盖率"), T("cells that exist as edges", "多少格效应在 KG 里有边"), 1), ("2", 2, T("same answers", "答案一致"), T("from edges vs from cohort", "由边得到的 vs 队列的"), 1), ("3", 4, T("same gain", "提升一致"), T("KG-trained vs cohort-trained", "KG 训练 vs 队列训练"), -1)):
        x = cols[i][0] + cols[i][1] / 2; ya = y1 + h; yb = y2 if i != 1 else y2 + h / 2 - 4; f.arrow(x, ya + 2, x, yb - 2, "s2", "3 3", 1.4, True); cy = (ya + y2) / 2 - 22
        f.o.append(f'<circle cx="{x:.1f}" cy="{cy:.1f}" r="10" {f.paint("s2")}/>'); f.o.append(f'<text x="{x:.1f}" y="{cy + 4:.1f}" font-size="11.5" text-anchor="middle" font-weight="700" fill="#ffffff">{n}</text>')
        f.text(x + 16 * side, cy - 2, a_, 11.5, "ink", "start" if side > 0 else "end", 600); f.text(x + 16 * side, cy + 12, b_, 10.2, "ink2", "start" if side > 0 else "end")
    f.line(10, 364, 34, 364, "ink2", 1.4); f.text(40, 368, T("measured", "已测到"), 10.5, "ink2"); f.line(110, 364, 134, 364, "ink2", 1.4, "5 4"); f.text(140, 368, T("to be tested", "待验证"), 10.5, "ink2"); f.line(222, 364, 246, 364, "s2", 1.4, "3 3"); f.text(252, 368, T("equivalence check", "等价性检验"), 10.5, "ink2")
    f.text(750, 386, T("If checks 1-3 hold, the KG can stand in for individual-level access when making questions and training.", "三项都成立 → 没有个体数据权限的人，也能只凭 KG 出题并训练模型。"), 10.8, "ink", "end", 600)
    return f

# ------------------------------------------------------------------ F8 worked examples: the cohort estimate against the number the model gives before and after post-training
EX2 = json.load(open(P + "/generated/examples2.json"))
def fnum(t):
    try: return float(str(t).replace("+", "").replace("−", "-"))
    except ValueError: return None
def examples(mode):
    rows = [e for e in EX2["comparison"] if e.get("truth_num")][:4]; en_ = mode in ENM
    f = Fig(760, 356, mode, "Four test comparisons on unseen entities: the cohort estimate of each quantity and the number the model gives for it before and after post-training", "四道没见过实体的测试比较题：每个量的队列估计值，以及模型训练前后给出的数值"); T = f.T
    legend(f, 12, 18, [("tick", "ink", T("cohort estimate", "队列估计值")), ("hollow", "mute", T("untrained model's answer", "未训练模型的回答")), ("dot", "s1", T("post-trained model's answer", "训练后模型的回答"))], 11.5, 18)
    TT = {("C2D", "within"): ("After {s}: rate ratio of new diagnoses", "有{s}的人：之后新诊断的发病率比"), ("C2B", "cross"): ("{s}: difference by condition history (SD)", "{s}：有某病史者与无病史者之差（标准差）"),
          ("B2C", "within"): ("Predicting {s}: hazard ratio per SD", "预测新诊断{s}：每高 1 个标准差的风险比"), ("R2B", "within"): ("Starting {s}: change in SD", "开始用{s}后的变化（标准差）")}
    RW = {True: T("right", "对"), False: T("wrong", "错")}
    for i, e in enumerate(rows):
        px = 12 + (i % 2) * 380; py = 38 + (i // 2) * 150; xl, xr = px + 162, px + 356; ratio = e["scale"] == "ratio"; null = 1.0 if ratio else 0.0; g = "ABC".index(e["gold"])
        tt = TT.get((e["family"], e["form"]), ("{s}", "{s}")); title = tt[0 if en_ else 1].format(s=e["subject_en" if en_ else "subject"]); title = title[:1].upper() + title[1:] if en_ else re.sub(r"([\u4e00-\u9fff])([A-Za-z0-9])", r"\1 \2", title)
        f.text(px, py + 14, title, min(11.5, 11.5 * 362 / tw(title, 11.5)), "ink", "start", 600)
        f.text(px, py + 30, T("letter question: ", "选项题：") + RW[e["before"] == e["gold"]] + " → " + RW[e["after"] == e["gold"]] + T(" after post-training", "（训练前 → 训练后）"), 10.5, "ink2")
        tv = e["truth_num"]; bv = [fnum(v) for v in e["number_before"]]; av = [fnum(v) for v in e["number_after"]]; vals = [v for v in tv + bv + av if v is not None] + [null]
        if ratio:
            lo, hi = min(vals) / 1.14, max(vals) * 1.14; X = lambda v: xl + (math.log(v) - math.log(lo)) / (math.log(hi) - math.log(lo)) * (xr - xl); ticks = [t for t in (0.25, 0.33, 0.5, 0.67, 1, 1.5, 2, 3, 4, 6, 8, 12) if lo <= t <= hi]; fmt = lambda v: f"{v:.2f}"; tf = lambda t: f"{t:g}"
        else:
            lo, hi = min(vals) - 0.045, max(vals) + 0.045; X = lambda v: xl + (v - lo) / (hi - lo) * (xr - xl); st = 0.1 if hi - lo <= 0.62 else 0.2; ticks = [round(k * st, 2) for k in range(int(math.floor(lo / st)), int(math.ceil(hi / st)) + 1) if lo <= k * st <= hi]; fmt = lambda v: f"{v:+.2f}".replace("-", "−"); tf = lambda t: ("0" if t == 0 else f"{t:+g}").replace("-", "−")
        for t in ticks: f.line(X(t), py + 42, X(t), py + 104, "grid"); f.text(X(t), py + 118, tf(t), 10.5, "ink2", "middle")
        f.line(X(null), py + 42, X(null), py + 104, "axis", 1.2, "3 3")
        for r in range(2):
            y = py + 60 + r * 30; nm_ = e["options_en" if en_ else "options"][r]; f.text(xl - 14, y + 4, nm_, min(11, 11 * 144 / tw(nm_, 11)), "ink", "end", 600 if r == g else None)
            if bv[r] is not None and av[r] is not None: f.line(X(bv[r]), y, X(av[r]), y, "s1", 2)
            f.line(X(tv[r]), y - 9, X(tv[r]), y + 9, "ink", 2.5); f.text(X(tv[r]), y - 13, fmt(tv[r]), 10, "ink2", "middle")
            if f.site: f.o.append(f'<rect x="{X(tv[r]) - 8:.1f}" y="{y - 11}" width="16" height="22" class="hit"{f.tip(nm_ + " · " + T("cohort estimate", "队列估计值") + ": " + fmt(tv[r]))}/>')
            if bv[r] is not None: f.dot(X(bv[r]), y, "mute", 4.5, tip=nm_ + " · " + T("untrained", "未训练") + ": " + fmt(bv[r]), hollow=True)
            if av[r] is not None: f.dot(X(av[r]), y, "s1", 5, tip=nm_ + " · " + T("post-trained", "训练后") + ": " + fmt(av[r]))
    f.text(12, 346, T("Bold label: the stronger effect, which is the gold answer. Ratio axes are logarithmic; the dashed line marks no effect.", "粗体标签：效应更强的一项，也就是正确答案。比值用对数轴；虚线是“无效应”的位置。"), 10.5, "ink2")
    return f

FIGS = dict(pipeline=pipeline, slope=slope, variety=variety, gains=gains, rl=rl, match=match, kg=kg, examples=examples)
os.makedirs(P + "/figures/preview", exist_ok=True); site = {}; site_en = {}
# The paper's own figures (restyle of 2026-12-08) are drawn by pt2_paper_figs.py with the kit in pt2_figkit.py; the drawings in this file stay for the site and for the two
# figures the paper does not use (slope, kg).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import pt2_paper_figs
for name, fn in FIGS.items():
    if name not in pt2_paper_figs.FIGS:
        s = fn("paper").svg(); p = f"{P}/figures/pt2_{name}"; open(p + ".svg", "w").write(s); subprocess.run(["rsvg-convert", "-f", "pdf", "-o", p + ".pdf", p + ".svg"], check=True); subprocess.run(["rsvg-convert", "-z", "2", "-o", f"{P}/figures/preview/{name}_en.png", p + ".svg"], check=True)
    z = fn("zhprev").svg(); open(f"{P}/figures/preview/{name}_zh.svg", "w").write(z); subprocess.run(["rsvg-convert", "-z", "2", "-o", f"{P}/figures/preview/{name}_zh.png", f"{P}/figures/preview/{name}_zh.svg"], check=True)
    site[name] = fn("site").svg(); site_en[name] = fn("site_en").svg()
pt2_paper_figs.draw_all(P); json.dump(site, open(P + "/generated/site_figs.json", "w"), ensure_ascii=False); json.dump(site_en, open(P + "/generated/site_figs_en.json", "w"), ensure_ascii=False); print("figures:", ", ".join(FIGS), "->", P + "/figures")
