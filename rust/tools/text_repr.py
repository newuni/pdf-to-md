"""Print repr() of a page's extracted text.

Usage: python3 tools/text_repr.py input.pdf page_index
"""

import sys

import fitz

doc = fitz.open(sys.argv[1])
page = doc[int(sys.argv[2])]
text = page.get_text("text")
print(repr(text[:80]))
raw = page.get_text("rawdict")
for b in raw["blocks"]:
    if b["type"] != 0:
        continue
    for line in b["lines"]:
        for s in line["spans"]:
            print(s["font"], repr("".join(c["c"] for c in s["chars"])[:40]))
            break
        break
    break
