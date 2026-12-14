"""Dump the rag path's `text_rects` per page.

Usage: python3 text_rects.py input.pdf
"""

import sys

import pymupdf
import pymupdf4llm
from pymupdf4llm.helpers.multi_column import column_boxes


def main() -> int:
    pymupdf4llm.use_layout(False)
    doc = pymupdf.open(sys.argv[1])
    for pno, page in enumerate(doc):
        paths = [
            {"rect": p["rect"], "width": p.get("width")}
            for p in page.get_drawings()
        ]
        rects = column_boxes(
            page,
            paths=paths,
            no_image_text=True,
            textpage=page.get_textpage(),
        )
        print(pno, [tuple(round(v, 2) for v in r) for r in rects])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())