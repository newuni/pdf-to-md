"""List the drawings of a page.

Usage: python3 tools/drawings_list.py input.pdf page_index
"""

import sys

import fitz

doc = fitz.open(sys.argv[1])
page = doc[int(sys.argv[2])]
for d in page.get_drawings():
    print("type=%s rect=%s w=%s fill=%s color=%s items=%s" % (
        d["type"],
        tuple(round(v, 3) for v in d["rect"]),
        d.get("width"),
        d.get("fill"),
        d.get("color"),
        [i[0] for i in d["items"]][:6]))
