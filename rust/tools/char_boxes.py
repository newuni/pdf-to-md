"""Print the bbox of the first chars of a page.

Usage: python3 tools/char_boxes.py input.pdf page_index [count]
"""

import sys

import fitz

doc = fitz.open(sys.argv[1])
page = doc[int(sys.argv[2])]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 6
raw = page.get_text("rawdict", flags=fitz.TEXT_ACCURATE_BBOXES)
k = 0
for b in raw["blocks"]:
    if b["type"] != 0:
        continue
    for line in b["lines"]:
        for s in line["spans"]:
            for ch in s["chars"]:
                print("%r bbox=%s size=%.3f font=%s" % (
                    ch["c"],
                    tuple(round(v, 3) for v in ch["bbox"]),
                    s["size"], s["font"]))
                k += 1
                if k >= n:
                    sys.exit(0)
