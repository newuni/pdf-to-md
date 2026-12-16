"""Dump pymupdf's page chars as `c origin_x origin_y size font`.

Usage: python3 tools/chars_dump.py input.pdf page_index
"""

import sys

import pymupdf

doc = pymupdf.open(sys.argv[1])
raw = doc[int(sys.argv[2])].get_text("rawdict")
for b in raw["blocks"]:
    if b["type"] != 0:
        continue
    for line in b["lines"]:
        for s in line["spans"]:
            for ch in s["chars"]:
                print(
                    "%s %.3f %.3f %.3f %s"
                    % (ch["c"], ch["origin"][0], ch["origin"][1], s["size"], s["font"])
                )
