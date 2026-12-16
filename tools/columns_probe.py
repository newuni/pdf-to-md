"""Dump pymupdf4llm's column boxes for one page, as ground truth.

Usage: columns_probe.py <pdf> [pageno]
"""

import sys

import pymupdf
import pymupdf4llm
from pymupdf4llm.helpers.multi_column import column_boxes

path = sys.argv[1]
pageno = int(sys.argv[2]) if len(sys.argv) > 2 else 0
doc = pymupdf.open(path)
page = doc[pageno]
paths = page.get_drawings()
textpage = page.get_textpage(flags=pymupdf.TEXT_ACCURATE_BBOXES)
boxes = column_boxes(
    page,
    no_image_text=True,
    textpage=textpage,
    paths=paths,
    avoid=[],
    ignore_images=False,
)
print(f"page={pageno} n={len(boxes)}")
for b in boxes:
    print(f"  ({b.x0:.4f}, {b.y0:.4f}, {b.x1:.4f}, {b.y1:.4f})")