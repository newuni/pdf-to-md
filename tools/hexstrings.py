"""List the hex strings of a page's content stream, in order.

Usage: python3 tools/hexstrings.py input.pdf page_index [count]
"""

import re
import sys

import fitz

doc = fitz.open(sys.argv[1])
page = doc[int(sys.argv[2])]
data = page.read_contents().decode("latin-1")
n = int(sys.argv[3]) if len(sys.argv) > 3 else 40
for m in re.findall(r"<[0-9A-Fa-f]+>\s*Tj", data)[:n]:
    print(m)
