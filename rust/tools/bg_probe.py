"""Ground truth for `get_bg_color`: the four corner colours of every page.

Usage: python3 bg_probe.py input/*.pdf
"""

import glob
import sys

import pymupdf


def bg_color(page):
    """Port of `get_bg_color` in pymupdf4llm's rag path."""
    r = page.rect
    clips = [
        (r.x0, r.y0, r.x0 + 10, r.y0 + 10),
        (r.x1 - 10, r.y0, r.x1, r.y0 + 10),
        (r.x0, r.y1 - 10, r.x0 + 10, r.y1),
        (r.x1 - 10, r.y1 - 10, r.x1, r.y1),
    ]
    ul = None
    for clip in clips:
        pix = page.get_pixmap(clip=clip)
        if not pix.samples or not pix.is_unicolor:
            return None
        pixel = pix.pixel(0, 0)
        if ul is None:
            ul = pixel
        elif ul != pixel:
            return None
    return ul


for pattern in sys.argv[1:]:
    for name in sorted(glob.glob(pattern)):
        doc = pymupdf.open(name)
        seen = {}
        for pno, page in enumerate(doc):
            page.remove_rotation()
            color = bg_color(page)
            seen.setdefault(color, []).append(pno)
        print(name, {str(k): len(v) for k, v in seen.items()})
        doc.close()