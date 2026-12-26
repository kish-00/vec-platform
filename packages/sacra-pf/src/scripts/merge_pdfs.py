"""Merge cover PDF (Playwright) + body PDF (ReportLab) -> final deliverable.

Normalizes every page to exact A4 before insertion (cover.md / report.md
size-pitfall rule), writes metadata, and reports page counts.
"""
import os
import sys


def _find_root():
    p = os.path.dirname(os.path.abspath(__file__))
    for _ in range(4):
        p = os.path.dirname(p)
        if os.path.exists(os.path.join(p, "data", "reference", "dags.csv")):
            return p
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


PKG = _find_root()
DOCS = os.path.join(PKG, "docs" if os.path.isdir(os.path.join(PKG, "docs")) else "download")
SCRIPTS = os.path.dirname(os.path.abspath(__file__))

from pypdf import PdfReader, PdfWriter

A4_W, A4_H = 595.28, 841.89


def normalize_page_to_a4(page):
    box = page.mediabox
    w, h = float(box.width), float(box.height)
    # tight tolerance: pdf_qa flags any size inconsistency, so scale
    # whenever the page deviates from exact A4 by more than 0.1pt
    if abs(w - A4_W) > 0.1 or abs(h - A4_H) > 0.1:
        page.scale_to(A4_W, A4_H)
    return page


def insert_cover(cover_pdf, body_pdf, output_pdf, title, author, subject):
    writer = PdfWriter()
    writer.add_page(normalize_page_to_a4(PdfReader(cover_pdf).pages[0]))
    for page in PdfReader(body_pdf).pages:
        writer.add_page(normalize_page_to_a4(page))
    writer.add_metadata({
        "/Title": title,
        "/Author": author,
        "/Creator": "Z.ai",
        "/Subject": subject,
    })
    with open(output_pdf, "wb") as f:
        writer.write(f)
    n = len(PdfReader(output_pdf).pages)
    print(f"wrote {output_pdf} ({n} pages)")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    jobs = {
        "technical": (
            os.path.join(SCRIPTS, "cover_technical.pdf"),
            os.path.join(SCRIPTS, "body_technical.pdf"),
            os.path.join(DOCS, "SACRA-PF_Technical_Documentation.pdf"),
            "SACRA-PF Technical Documentation",
            "System model, algorithms, and full experimental evaluation of "
            "statistics-guaranteed admission control for vehicular edge "
            "computing"),
        "developer": (
            os.path.join(SCRIPTS, "cover_developer.pdf"),
            os.path.join(SCRIPTS, "body_developer.pdf"),
            os.path.join(DOCS, "SACRA-PF_Developer_Documentation.pdf"),
            "SACRA-PF Developer Documentation",
            "Repository guide, dataset schema, module APIs, experiment "
            "protocol, and extension recipes"),
    }
    os.makedirs(DOCS, exist_ok=True)
    for name, (cov, body, out, title, subj) in jobs.items():
        if which in (name, "both"):
            insert_cover(cov, body, out, title,
                         "SACRA-PF Research Implementation", subj)
