"""Print the head of a page's content stream.

Usage: python3 stream_head.py input.pdf page_index [count]
"""

import sys

import fitz

doc = fitz.open(sys.argv[1])
page = doc[int(sys.argv[2])]
data = page.read_contents()
n = int(sys.argv[3]) if len(sys.argv) > 3 else 600
print(data[:n].decode("utf-8", "replace"))
