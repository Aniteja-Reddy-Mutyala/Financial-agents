import re, os, matplotlib
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
                                PageBreak, CondPageBreak, KeepTogether, ListFlowable, ListItem)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from PIL import Image as PILImage

import argparse, sys, json
ap = argparse.ArgumentParser(description="Render a learnings markdown file to PDF")
ap.add_argument("--md", default="LEARNINGS_AND_PRODUCTION_ROADMAP.md", help="markdown path (relative to docs/ or absolute)")
ap.add_argument("--pdf", default=None, help="output pdf path (default: same name as --md)")
ap.add_argument("--title", default="Learnings, Hardest Problems,<br/>and the Road to Production")
ap.add_argument("--subtitle", default="Northern Trust Compliance Agent: a multi-agent LangGraph project")
ap.add_argument("--note", default="Compiled from git history, per-agent skill files and the README. Numbers shown were measured and recorded in the repo.")
ap.add_argument("--figures", action="store_true", help="insert the main document's figures (docs/img/*.png)")
args = ap.parse_args()
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
MD = args.md if os.path.isabs(args.md) else D + args.md
PDF = args.pdf or MD[:-3] + ".pdf"
fd = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf/")
for n, f in [("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"), ("DV-I", "DejaVuSans-Oblique.ttf"),
             ("DV-BI", "DejaVuSans-BoldOblique.ttf"), ("DVM", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(n, fd + f))
addMapping("DV", 0, 0, "DV"); addMapping("DV", 1, 0, "DV-B"); addMapping("DV", 0, 1, "DV-I"); addMapping("DV", 1, 1, "DV-BI")

NAVY = colors.HexColor("#1F3A5F"); TEAL = colors.HexColor("#2A9D8F")
body = ParagraphStyle("b", fontName="DV", fontSize=9.2, leading=13.2, spaceAfter=5)
cell = ParagraphStyle("c", parent=body, fontSize=8, leading=10.8, spaceAfter=0)
cellh = ParagraphStyle("ch", parent=cell, fontName="DV-B", textColor=colors.white)
h1 = ParagraphStyle("h1", fontName="DV-B", fontSize=16, leading=20, textColor=NAVY, spaceBefore=14, spaceAfter=8, keepWithNext=1)
h2 = ParagraphStyle("h2", fontName="DV-B", fontSize=11.5, leading=15, textColor=TEAL, spaceBefore=10, spaceAfter=4, keepWithNext=1)
title = ParagraphStyle("t", fontName="DV-B", fontSize=24, leading=30, textColor=NAVY, alignment=0)
sub = ParagraphStyle("s", parent=body, fontSize=11, textColor=colors.grey)
bul = ParagraphStyle("bu", parent=body, spaceAfter=2.5)

def inline(t):
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = re.sub(r"`([^`]+)`", r'<font name="DVM" size="8" color="#9B2C4B">\1</font>', t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*([^*]+)\*(?!\w)", r"<i>\1</i>", t)
    return t

FIG=[0]
def img(name, caption):
    FIG[0]+=1; caption=f"Figure {FIG[0]}. {caption}"
    p = D + "img/" + name; w, h = PILImage.open(p).size
    W = 6.6*inch; H = W*h/w
    if H > 4.2*inch: H = 4.2*inch; W = H*w/h
    return KeepTogether([Image(p, W, H), Paragraph(f"<i>{caption}</i>", ParagraphStyle("cap", parent=body, fontSize=8, textColor=colors.grey, alignment=1)), Spacer(1, 6)])

after_section = {
    "Part 1": [("01_architecture.png", "How a request flows through the system.")],
    "A.": [("05_code_contract.png", "Validate and compute in code; use prompts only as hints.")],
    "C.": [("08_lossy_hop.png", "How a planner rewrite changed retrieval.")],
    "D.": [("04_fail_open.png", "Issue #9: the fail-open policy and its fix.")],
    "G.": [("02_rag_quality.png", "Structural metrics hid the real answer quality."), ("03_rag_root_causes.png", "The stacked root causes, one layer at a time.")],
    "H.": [("09_overfitting.png", "Small gains sit inside the noise; hints inflate in-distribution results.")],
    "Part 3": [("07_difficulty.png", "Relative difficulty (author's judgement from the history).")],
    "Part 4": [("06_roadmap.png", "Production-readiness roadmap by priority.")],
}
def key_of(h):
    m = re.match(r"(Part \d|[A-Z]\.)", h); return m.group(1) if m else None

lines = open(MD).read().split("\n")
story = [Spacer(1, 1.6*inch), Paragraph(args.title, title), Spacer(1, 10),
         Paragraph(args.subtitle, sub), Spacer(1, 6),
         Paragraph(args.note, sub), PageBreak()]
cur = None; i = 0; pending = []
def flush():
    global pending
    for n, c in pending: story.append(img(n, c))
    pending = []
while i < len(lines):
    l = lines[i]
    if l.startswith("# "): i += 1; continue
    if l.startswith("## ") or l.startswith("### "):
        flush(); story.append(CondPageBreak(1.6*inch))
        txt = l.lstrip("#").strip(); k = key_of(txt)
        story.append(Paragraph(inline(txt), h1 if l.startswith("## ") else h2))
        pending = list(after_section.get(k, [])) if (k and args.figures) else []
        i += 1; continue
    if l.strip() == "---" or not l.strip(): i += 1; continue
    if l.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            if not re.match(r"^\|[\s\-|]+\|$", lines[i]): rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
            i += 1
        n = len(rows[0]); widths = {2: [1.9, 4.9], 3: [0.35, 2.4, 4.05]}.get(n, None)
        if n == 3 and not rows[0][0].startswith("#"): widths = [1.9, 2.4, 2.5]
        data = [[Paragraph(inline(c), cellh) for c in rows[0]]] + [[Paragraph(inline(c), cell) for c in r] for r in rows[1:]]
        t = Table(data, colWidths=[w*inch for w in widths] if widths else None, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF2F7")]),
                               ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#C5CEDA")),
                               ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        story += [t, Spacer(1, 8)]; continue
    m = re.match(r"^(\s*)(- |\d+\. )(.*)", l)
    if m:
        first_i = i; items = []
        while i < len(lines):
            mm = re.match(r"^(\s*)(- |\d+\. )(.*)", lines[i])
            if not mm: break
            txt = mm.group(3); i += 1
            while i < len(lines) and lines[i].startswith("  ") and not re.match(r"^\s*(- |\d+\. )", lines[i]) and lines[i].strip():
                txt += " " + lines[i].strip(); i += 1
            items.append((bool(re.match(r"\d", mm.group(2))), len(mm.group(1)), txt))
        ordered = items[0][0]; first = int(re.match(r"\d+", lines[first_i].strip()).group()) if ordered else 1
        flow = ListFlowable([ListItem(Paragraph(inline(t), bul), leftIndent=14 + ind*6) for _, ind, t in items],
                            bulletType="1" if ordered else "bullet", start=first if ordered else "•", leftIndent=14, bulletFontName="DV", bulletFontSize=8)
        story += [flow, Spacer(1, 4)]; continue
    para = l.strip(); i += 1
    while i < len(lines) and lines[i].strip() and not re.match(r"^(\s*(- |\d+\. )|#|\||---)", lines[i]):
        para += " " + lines[i].strip(); i += 1
    story.append(Paragraph(inline(para), body))
flush()

def footer(c, d):
    c.saveState(); c.setFont("DV", 7.5); c.setFillColor(colors.grey)
    c.drawString(0.8*inch, 0.5*inch, re.sub("<br/>", " ", args.title)[:60]); c.drawRightString(letter[0]-0.8*inch, 0.5*inch, f"Page {d.page}"); c.restoreState()
doc = SimpleDocTemplate(PDF, pagesize=letter, leftMargin=0.8*inch, rightMargin=0.8*inch,
                        topMargin=0.8*inch, bottomMargin=0.8*inch, title=re.sub("<br/>", " ", args.title))
doc.build(story, onFirstPage=lambda c, d: None, onLaterPages=footer)
print("built", PDF)
