"""Ground truth for `_get_header` (pymupdf/table.py L1964).

For every table the rag path finds, dump the header pymupdf picked plus the
two dominant colours `top_row_bg_color` compares, so the Rust port can be
checked against real pages instead of guesses.

Usage: python3 header_probe.py input/*.pdf
"""

import glob
import sys

import pymupdf
import pymupdf4llm

pymupdf4llm.use_layout(False)


def top_row_bg_colors(page, rows):
    """The two `color_topusage()[1]` values of `_get_header`."""
    bbox0 = pymupdf.Rect(rows[0].bbox)
    bboxt = bbox0 + (0, -bbox0.height, 0, -bbox0.height)
    c0 = page.get_pixmap(clip=bbox0).color_topusage()[1]
    ct = page.get_pixmap(clip=bboxt).color_topusage()[1]
    return c0, ct


def rect_list(rects):
    return [None if r is None else tuple(round(v, 2) for v in r) for r in rects]


def main() -> int:
    for pattern in sys.argv[1:]:
        for name in sorted(glob.glob(pattern)):
            doc = pymupdf.open(name)
            print(f"== {name}")
            for pno, page in enumerate(doc):
                page.remove_rotation()
                tabs = page.find_tables(
                    clip=page.rect, strategy="lines_strict", use_layout=False
                )
                for t in tabs.tables:
                    if t.row_count < 2 or t.col_count < 2:
                        continue
                    hdr = t.header
                    print(f"  p{pno} bbox={tuple(round(v, 2) for v in t.bbox)}")
                    print(f"    rows={rect_list([r.bbox for r in t.rows])}")
                    print(f"    cells={rect_list(t.cells)}")
                    print(f"    header.bbox={tuple(round(v, 2) for v in hdr.bbox)}")
                    print(f"    header.external={hdr.external}")
                    print(f"    header.cells={rect_list(hdr.cells)}")
                    print(f"    header.names={hdr.names}")
                    try:
                        c0, ct = top_row_bg_colors(page, t.rows)
                    except Exception as exc:  # empty clip
                        c0, ct = None, None
                    print(f"    bg={c0} vs {ct} equal={c0 == ct}")
            doc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())