"""Print a ToUnicode CMap stream.

Usage: python3 tools/tounicode.py input.pdf xref
"""

import sys

import fitz

doc = fitz.open(sys.argv[1])
xref = int(sys.argv[2])
data = doc.xref_stream(xref)
print(data.decode("utf-8", "replace"))
