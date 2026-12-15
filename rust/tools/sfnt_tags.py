"""List the tables of an embedded font stream.

Usage: python3 tools/sfnt_tags.py input.pdf xref
"""

import sys

import fitz

doc = fitz.open(sys.argv[1])
stream = doc.xref_stream(int(sys.argv[2]))
print("len=%d head=%r" % (len(stream), stream[:16]))
if len(stream) < 12:
    sys.exit(0)
count = int.from_bytes(stream[4:6], "big")
for i in range(count):
    e = stream[12 + i * 16: 12 + (i + 1) * 16]
    print(e[:4], e[8:12].hex(), "len=%d" % int.from_bytes(e[12:16], "big"))
