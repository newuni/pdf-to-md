"""Compare line-based table detection with and without the layout gate."""

import sys

import pymupdf
import pymupdf4llm

pdf = sys.argv[1]
doc = pymupdf.open(pdf)
for pno, page in enumerate(doc):
    with_layout = page.find_tables(clip=page.rect, strategy="lines_strict")
    plain = page.find_tables(
        clip=page.rect, strategy="lines_strict", use_layout=False
    )
    layout = page.get_layout(return_raw=True)
    boxes = [b for b in (layout or []) if b[-1] == "table"]
    print(
        f"page {pno}: layout={len(with_layout.tables)} "
        f"plain={len(plain.tables)} layout_boxes={len(boxes)}"
    )
    for t in plain.tables:
        print(f"   plain {tuple(round(v, 1) for v in t.bbox)}")