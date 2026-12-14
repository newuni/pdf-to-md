import json, sys, collections
import pymupdf
doc = pymupdf.open(sys.argv[1])
page = doc[int(sys.argv[2])]
raw = page.get_text("rawdict")
c = collections.Counter()
for b in raw["blocks"]:
    if b["type"] != 0: continue
    for l in b["lines"]:
        for s in l["spans"]:
            c[s["font"]] += len(s["chars"])
print(dict(c), sum(c.values()))
