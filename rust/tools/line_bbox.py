"""Compare MuPDF's line bbox with the union of its char bboxes.

Run:  python3 rust/tools/line_bbox.py "input/some.pdf" [page ...]
"""

import sys

import pymupdf

doc = pymupdf.open(sys.argv[1])
pages = [int(p) for p in sys.argv[2:]] or range(doc.page_count)

for pno in pages:
    page = doc[pno]
    for b in page.get_text("rawdict")["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            boxes = [c["bbox"] for s in l["spans"] for c in s["chars"]]
            if not boxes:
                continue
            x0 = min(c[0] for c in boxes)
            y0 = min(c[1] for c in boxes)
            x1 = max(c[2] for c in boxes)
            y1 = max(c[3] for c in boxes)
            lb = l["bbox"]
            span = l["spans"][0]
            if (
                abs(lb[0] - x0) > 0.01
                or abs(lb[1] - y0) > 0.01
                or abs(lb[2] - x1) > 0.01
                or abs(lb[3] - y1) > 0.01
            ):
                print(
                    f"p{pno} line={tuple(round(v, 2) for v in lb)} "
                    f"chars={tuple(round(v, 2) for v in (x0, y0, x1, y1))} "
                    f"asc={span.get('ascender')} desc={span.get('descender')} "
                    f"font={span['font']!r} size={span['size']} "
                    f"text={l['spans'][0]['text'][:20]!r}"
                )