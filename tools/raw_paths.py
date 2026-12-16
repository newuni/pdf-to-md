"""Dump a page's raw drawings.

Usage: python3 raw_paths.py input.pdf page_index
"""

import sys

import pymupdf

doc = pymupdf.open(sys.argv[1])
page = doc[int(sys.argv[2])]
for p in page.get_drawings():
    r = p["rect"]
    print(tuple(round(v, 2) for v in r), p["type"], p.get("fill"), p.get("width"))
