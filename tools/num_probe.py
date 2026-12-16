"""Print, at full precision, the points of one page's drawings.

Tells what MuPDF's number parser produced, which a `%.2f` dump hides.
"""

import glob
import sys

import pymupdf

pattern = sys.argv[1]
number = int(sys.argv[2])
doc = pymupdf.open(glob.glob(pattern)[0])
page = doc[number]
page.remove_rotation()
for d in page.get_drawings():
    for item in d["items"]:
        if item[0] == "re":
            r = item[1]
            print("re", [repr(v) for v in (r.x0, r.y0, r.x1, r.y1)])
        elif item[0] in ("l", "c", "qu"):
            pts = item[1:]
            print(item[0], [repr(c.x) for c in pts], [repr(c.y) for c in pts])