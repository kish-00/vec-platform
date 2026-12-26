"""Merge cover + body PDFs into final documentation PDF."""
import os
from pypdf import PdfReader, PdfWriter

A4_W, A4_H = 595.28, 841.89  # A4 in points

def normalize_page_to_a4(page):
    box = page.mediabox
    w, h = float(box.width), float(box.height)
    # Always scale to exact A4 dimensions (595.28 x 841.89) to avoid
    # sub-pixel mismatches between Playwright cover and ReportLab body.
    if abs(w - A4_W) > 0.1 or abs(h - A4_H) > 0.1:
        page.scale_to(A4_W, A4_H)
    return page

cover_pdf = "/home/z/my-project/scripts/cover.pdf"
body_pdf = "/home/z/my-project/scripts/docs_body.pdf"
output_pdf = "/home/z/my-project/download/CP-RBD_Real-Data_Simulation_Documentation.pdf"

writer = PdfWriter()
# Cover as page 1
cover_page = PdfReader(cover_pdf).pages[0]
writer.add_page(normalize_page_to_a4(cover_page))
# Body pages follow
for page in PdfReader(body_pdf).pages:
    writer.add_page(normalize_page_to_a4(page))
writer.add_metadata({
    '/Title': 'CP-RBD Real-Data Simulation Documentation',
    '/Author': 'CP-RBD Project',
    '/Creator': 'CP-RBD Project',
    '/Subject': 'Technical documentation for CP-RBD simulation on real vehicular network data',
})
with open(output_pdf, 'wb') as f:
    writer.write(f)
print(f"Merged PDF: {output_pdf}")
print(f"  Pages: {len(writer.pages)}")
print(f"  Size: {os.path.getsize(output_pdf) / 1024:.1f} KB")
