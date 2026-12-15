"""Print the object of every font used on a page.

Usage: python3 tools/font_obj.py input.pdf page_index [xref]
"""

import sys

import fitz

doc = fitz.open(sys.argv[1])
page = doc[int(sys.argv[2])]
want = int(sys.argv[3]) if len(sys.argv) > 3 else None
for o in page.get_fonts():
    xref = o[0]
    if want is not None and xref != want:
        continue
    print(xref, o[3], o[4], doc.xref_object(xref).replace("\n", " ")[:400])
