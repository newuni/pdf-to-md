"""Print one indirect object.

Usage: python3 tools/obj.py input.pdf xref
"""

import sys

import fitz

doc = fitz.open(sys.argv[1])
print(doc.xref_object(int(sys.argv[2])).replace("\n", " ")[:600])
