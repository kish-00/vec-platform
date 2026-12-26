"""Shared ReportLab infrastructure for the SACRA-PF documentation PDFs.

Implements the pdf-skill Report brief requirements:
- Font registration (FreeSerif family + DejaVuSans) + registerFontFamily
- install_font_fallback() from the skill's pdf.py
- Template 07 "Crystal Blue" fixed body palette (see typesetting/cover.md)
- TocDocTemplate + multiBuild TOC machinery with clickable links
- fit_image / safe_keep_together / callout metrics box helpers
- Header/footer canvas callbacks with standard page numbering
"""
import hashlib
import os
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak,
                                Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

# Optional: local PDF-skill QA helpers (present only in the build
# environment; not required to rebuild the docs or run the experiments).
SKILL_SCRIPTS = os.environ.get("SACRA_PDF_SKILL_SCRIPTS", "")
if SKILL_SCRIPTS and os.path.isdir(SKILL_SCRIPTS) and SKILL_SCRIPTS not in sys.path:
    sys.path.insert(0, SKILL_SCRIPTS)

FONT_DIR = "/usr/share/fonts"

# ── Font registration (Report brief "Guaranteed Success Method") ──────────
pdfmetrics.registerFont(TTFont("FreeSerif", f"{FONT_DIR}/truetype/freefont/FreeSerif.ttf"))
pdfmetrics.registerFont(TTFont("FreeSerif-Bold", f"{FONT_DIR}/truetype/freefont/FreeSerifBold.ttf"))
pdfmetrics.registerFont(TTFont("FreeSerif-Italic", f"{FONT_DIR}/truetype/freefont/FreeSerifItalic.ttf"))
pdfmetrics.registerFont(TTFont("FreeSerif-BoldItalic", f"{FONT_DIR}/truetype/freefont/FreeSerifBoldItalic.ttf"))
pdfmetrics.registerFont(TTFont("NotoSerifSC", f"{FONT_DIR}/truetype/noto-serif-sc/NotoSerifSC-Regular.ttf"))
pdfmetrics.registerFont(TTFont("NotoSerifSC-Bold", f"{FONT_DIR}/truetype/noto-serif-sc/NotoSerifSC-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DejaVuSans", f"{FONT_DIR}/truetype/dejavu/DejaVuSansMono.ttf"))
registerFontFamily("FreeSerif", normal="FreeSerif", bold="FreeSerif-Bold",
                   italic="FreeSerif-Italic", boldItalic="FreeSerif-BoldItalic")
registerFontFamily("NotoSerifSC", normal="NotoSerifSC", bold="NotoSerifSC-Bold")
registerFontFamily("DejaVuSans", normal="DejaVuSans", bold="DejaVuSans")

try:
    from pdf import install_font_fallback  # noqa: E402  (skill helper)
except ImportError:      # helper only exists in the build environment
    def install_font_fallback(*_a, **_k):
        return None
install_font_fallback()

# ── Template 07 "Crystal Blue" fixed body palette (typesetting/cover.md) ──
PAGE_BG      = colors.HexColor("#f5f8fc")   # XL tier
SECTION_BG   = colors.HexColor("#edf2f9")   # XL tier
CARD_BG      = colors.HexColor("#e4ecf5")   # L tier
TABLE_STRIPE = colors.HexColor("#eef3fa")   # L tier
HEADER_FILL  = colors.HexColor("#1a4a7a")   # M tier (table headers)
BORDER       = colors.HexColor("#c0d0e2")   # S tier
ACCENT       = colors.HexColor("#2d7ab3")   # XS tier
TEXT_PRIMARY = colors.HexColor("#142840")
TEXT_MUTED   = colors.HexColor("#5a7a96")

TABLE_HEADER_COLOR = HEADER_FILL
TABLE_ROW_EVEN = colors.white
TABLE_ROW_ODD = TABLE_STRIPE

# ── Page geometry (symmetric margins - overflow.md 1.5) ────────────────────
MARGIN = 0.9 * inch
PAGE_W, PAGE_H = A4
AVAIL_W = PAGE_W - 2 * MARGIN
AVAIL_H = PAGE_H - 2 * MARGIN
H1_ORPHAN = AVAIL_H * 0.25          # pagination.md 3/4-threshold rule

# ── Paragraph styles (Report brief Component Reference) ───────────────────
S = {}
S["body"] = ParagraphStyle("Body", fontName="FreeSerif", fontSize=10.5,
                           leading=16.5, alignment=TA_JUSTIFY,
                           textColor=TEXT_PRIMARY, spaceBefore=0, spaceAfter=8)
S["bullet"] = ParagraphStyle("Bullet", parent=S["body"], alignment=TA_LEFT,
                             leftIndent=16, bulletIndent=4, spaceAfter=5)
S["h1"] = ParagraphStyle("H1", fontName="FreeSerif-Bold", fontSize=21,
                         leading=26, textColor=HEADER_FILL,
                         spaceBefore=16, spaceAfter=10)
S["h2"] = ParagraphStyle("H2", fontName="FreeSerif-Bold", fontSize=14.5,
                         leading=19, textColor=TEXT_PRIMARY,
                         spaceBefore=13, spaceAfter=7)
S["h3"] = ParagraphStyle("H3", fontName="FreeSerif-Bold", fontSize=11.5,
                         leading=15, textColor=TEXT_PRIMARY,
                         spaceBefore=10, spaceAfter=5)
S["caption"] = ParagraphStyle("Caption", fontName="FreeSerif", fontSize=8.5,
                              leading=11.5, alignment=TA_CENTER,
                              textColor=TEXT_MUTED, spaceBefore=3, spaceAfter=6)
S["quote"] = ParagraphStyle("Quote", fontName="FreeSerif-Italic", fontSize=10.5,
                            leading=16, leftIndent=24, textColor=TEXT_MUTED,
                            spaceBefore=8, spaceAfter=8)
S["code"] = ParagraphStyle("Code", fontName="DejaVuSans", fontSize=8.0,
                           leading=11.5, alignment=TA_LEFT,
                           textColor=TEXT_PRIMARY, backColor=CARD_BG,
                           borderPadding=6, leftIndent=8, spaceBefore=6,
                           spaceAfter=8)
S["th"] = ParagraphStyle("TH", fontName="FreeSerif", fontSize=9,
                         leading=12, alignment=TA_CENTER, textColor=colors.white)
S["td"] = ParagraphStyle("TD", fontName="FreeSerif", fontSize=9,
                         leading=12, alignment=TA_CENTER, textColor=TEXT_PRIMARY)
S["td_l"] = ParagraphStyle("TDL", parent=S["td"], alignment=TA_LEFT)
S["stat"] = ParagraphStyle("Stat", fontName="FreeSerif-Bold", fontSize=17,
                           leading=21, textColor=ACCENT, alignment=TA_CENTER)
S["stat_lbl"] = ParagraphStyle("StatLbl", fontName="FreeSerif", fontSize=8,
                               leading=10.5, textColor=TEXT_MUTED,
                               alignment=TA_CENTER)
S["toc0"] = ParagraphStyle("TOC0", fontName="FreeSerif-Bold", fontSize=11,
                           leading=17, leftIndent=6, textColor=TEXT_PRIMARY)
S["toc1"] = ParagraphStyle("TOC1", fontName="FreeSerif", fontSize=9.5,
                           leading=14.5, leftIndent=26, textColor=TEXT_MUTED)
S["toc_title"] = ParagraphStyle("TOCTitle", fontName="FreeSerif-Bold",
                                fontSize=19, leading=24, textColor=HEADER_FILL,
                                spaceAfter=14)


class TocDocTemplate(SimpleDocTemplate):
    """SimpleDocTemplate + TOC notification (clickable keys)."""

    def afterFlowable(self, flowable):
        if hasattr(flowable, "bookmark_name"):
            level = getattr(flowable, "bookmark_level", 0)
            text = getattr(flowable, "bookmark_text", "")
            key = getattr(flowable, "bookmark_key", "")
            self.notify("TOCEntry", (level, text, self.page, key))
            # destination is already defined by <a name="key"/> in the
            # heading Paragraph; only add the sidebar outline entry here
            # (a second bookmarkPage(key) would duplicate the destination)
            self.canv.addOutlineEntry(text, key, level=level, closed=False)


def heading(text, level=0):
    """Bookmarked heading paragraph (TOC level 0 = H1, 1 = H2)."""
    key = "h_" + hashlib.md5(text.encode()).hexdigest()[:8]
    style = S["h1"] if level == 0 else S["h2"]
    p = Paragraph(f'<a name="{key}"/><b>{text}</b>', style)
    p.bookmark_name = key
    p.bookmark_level = level
    p.bookmark_text = text
    p.bookmark_key = key
    return p


def h1_block(text, first_para=None):
    """H1 with orphan prevention, optionally kept with its first paragraph."""
    items = [CondPageBreak(H1_ORPHAN), heading(text, 0)]
    if first_para is not None:
        items.append(first_para)
    return items


def para(text):
    # bind em-dashes to the preceding word so a dash never starts a line
    # (pagination.md CJK/punctuation rule, also applies to English dashes)
    text = text.replace(" \u2014 ", "\u00a0\u2014 ")
    return Paragraph(text, S["body"])


def bullet(text):
    return Paragraph(f"\u2022  {text}", S["bullet"])


def make_table(header, rows, ratios, align_first_left=True, font_size=9):
    """Palette-compliant table: HEADER_FILL header, TABLE_STRIPE odd rows,
    all cells Paragraph(), proportional widths <= AVAIL_W, centered."""
    th = ParagraphStyle("th_x", parent=S["th"], fontSize=font_size)
    td = ParagraphStyle("td_x", parent=S["td"], fontSize=font_size)
    tdl = ParagraphStyle("tdl_x", parent=S["td_l"], fontSize=font_size)
    col_w = [r * AVAIL_W for r in ratios]
    assert abs(sum(ratios) - 1.0) < 1e-6 and sum(col_w) <= AVAIL_W + 0.5
    data = [[Paragraph(f"<b>{h}</b>", th) for h in header]]
    for row in rows:
        cells = []
        for j, cell in enumerate(row):
            sty = tdl if (j == 0 and align_first_left) else td
            cells.append(Paragraph(str(cell), sty))
        data.append(cells)
    t = Table(data, colWidths=col_w, hAlign="CENTER", repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), TABLE_HEADER_COLOR),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]
    for i in range(1, len(data)):
        style.append(("BACKGROUND", (0, i), (-1, i),
                      TABLE_ROW_ODD if i % 2 == 1 else TABLE_ROW_EVEN))
    t.setStyle(TableStyle(style))
    return t


def table_block(title_text, rows, ratios=None, caption_text="",
                align_first_left=True, font_size=9):
    """Spacer - table (title kept with it) - caption - Spacer.
    rows: list of string lists; ratios: column fractions (default equal).
    Call styles accepted: (title, rows, ratios, caption) or
    (title, rows, caption). A string in the ratios slot is treated as the
    caption to keep both call sites safe."""
    if isinstance(ratios, str):
        caption_text = ratios
        ratios = None
    if isinstance(rows, Table):
        tbl = rows
    else:
        if ratios is None:
            ratios = [1.0 / len(rows[0])] * len(rows[0])
        tbl = make_table([h for h in rows[0]], rows[1:], ratios,
                         align_first_left=align_first_left, font_size=font_size)
    out = [Spacer(1, 14)]
    if title_text:
        out.extend([KeepTogether([Paragraph(f"<b>{title_text}</b>", S["h3"]), tbl])])
    else:
        out.append(tbl)
    out += [Spacer(1, 6), Paragraph(caption_text, S["caption"]), Spacer(1, 12)]
    return out


def fit_image(path, max_w=None, max_h=None):
    """Aspect-preserving image fit (overflow.md 3)."""
    from PIL import Image as PILImage
    max_w = max_w or AVAIL_W
    max_h = max_h or A4[1] * 0.35
    ow, oh = PILImage.open(path).size
    ratio = min(max_w / ow if ow > max_w else 1.0,
                max_h / oh if oh > max_h else 1.0)
    return Image(path, width=ow * ratio, height=oh * ratio)


def figure_block(path, caption_text, max_h=None):
    """Chart with Spacer(24) guards + KeepTogether(image, caption)."""
    img = fit_image(path, max_h=max_h)
    return [Spacer(1, 16),
            KeepTogether([img, Paragraph(caption_text, S["caption"])]),
            Spacer(1, 14)]


def callout_row(stats):
    """Row of metric callout boxes. stats = [(value, label), ...]."""
    n = len(stats)
    gap = 10
    box_w = (AVAIL_W - gap * (n - 1)) / n
    boxes = []
    for val, lbl in stats:
        inner = Table(
            [[Paragraph(f"<b>{val}</b>", S["stat"])],
             [Paragraph(lbl, S["stat_lbl"])]],
            colWidths=[box_w - 2])
        inner.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), CARD_BG),
            ("BOX", (0, 0), (-1, -1), 0.8, ACCENT),
            ("TOPPADDING", (0, 0), (-1, 0), 8),
            ("BOTTOMPADDING", (0, -1), (-1, -1), 8),
            ("TOPPADDING", (0, 1), (-1, 1), 1),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 1),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        boxes.append(inner)
    row = Table([boxes], colWidths=[box_w] * n, hAlign="CENTER")
    row.setStyle(TableStyle([
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return [Spacer(1, 10), row, Spacer(1, 12)]


def code_block(text):
    return Paragraph(text.replace("&", "&").replace("<", "<")
                     .replace(">", ">").replace("\n", "<br/>")
                     .replace(" ", " "), S["code"])


def _header_footer(doc_title, author):
    def draw(canvas, doc):
        canvas.saveState()
        # header: muted title left + accent rule
        canvas.setFont("FreeSerif", 7.5)
        canvas.setFillColor(TEXT_MUTED)
        canvas.drawString(MARGIN, PAGE_H - 0.55 * inch, doc_title)
        canvas.setStrokeColor(ACCENT)
        canvas.setLineWidth(1.2)
        canvas.line(MARGIN, PAGE_H - 0.62 * inch, PAGE_W - MARGIN, PAGE_H - 0.62 * inch)
        # footer: light rule + author left, page number right
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.6)
        canvas.line(MARGIN, 0.62 * inch, PAGE_W - MARGIN, 0.62 * inch)
        canvas.setFont("FreeSerif", 7.5)
        canvas.setFillColor(TEXT_MUTED)
        canvas.drawString(MARGIN, 0.45 * inch, author)
        canvas.drawRightString(PAGE_W - MARGIN, 0.45 * inch, str(doc.page))
        canvas.restoreState()
    return draw


def build_doc(path, title, subject, author, story):
    """Build body PDF with TOC machinery (multiBuild) + header/footer."""
    hf = _header_footer(title, author)
    doc = TocDocTemplate(
        path, pagesize=A4,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=MARGIN, bottomMargin=MARGIN,
        title=title, author=author, creator="Z.ai", subject=subject)
    doc.multiBuild(story, onFirstPage=hf, onLaterPages=hf)
    return doc


def toc_flowable():
    toc = TableOfContents()
    toc.levelStyles = [S["toc0"], S["toc1"]]
    toc.dotsMinLevel = 0
    return toc


def toc_page():
    return [Paragraph("<b>Table of Contents</b>", S["toc_title"]),
            toc_flowable(), Spacer(1, 1)]
