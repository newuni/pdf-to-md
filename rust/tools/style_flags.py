"""Print char_flags of the spans on a page, with style collection on.

Usage: python3 tools/style_flags.py input.pdf page_index
"""

import sys

import pymupdf

doc = pymupdf.open(sys.argv[1])
page = doc[int(sys.argv[2])]
flags = pymupdf.TEXTFLAGS_TEXT | pymupdf.TEXT_COLLECT_STYLES | pymupdf.TEXT_MEDIABOX_CLIP
raw = page.get_text("dict", flags=flags)
for b in raw["blocks"]:
    if b["type"] != 0:
        continue
    for line in b["lines"]:
        for s in line["spans"]:
            print("cf=%-5d %r" % (s["char_flags"], s["text"][:40]))
