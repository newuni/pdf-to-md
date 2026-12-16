"""Count the text operators of a page's content stream.

Usage: python3 tools/ops_count.py input.pdf page_index
"""

import collections
import re
import sys

import fitz

doc = fitz.open(sys.argv[1])
page = doc[int(sys.argv[2])]
data = page.read_contents()
text = data.decode("utf-8", "replace")
fonts = re.findall(r"/(\S+)\s+[\d.]+\s+Tf", text)
shows = re.findall(r"\bTj\b|\bTJ\b", text)
print("bytes", len(text))
print("Tf", len(fonts), collections.Counter(fonts).most_common(5))
print("shows", len(shows))
print("Do", len(re.findall(r"\bDo\b", text)))
print("streams", len(page.get_contents()))
