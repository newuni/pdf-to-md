"""Ground truth for `IdentifyHeaders`: the rounded-size histogram of a PDF.

Usage: python3 fontsizes_probe.py input/*.pdf
"""

import glob
import sys
from collections import defaultdict

import pymupdf


for pattern in sys.argv[1:]:
    for name in sorted(glob.glob(pattern)):
        doc = pymupdf.open(name)
        fontsizes = defaultdict(int)
        for page in doc:
            page.remove_rotation()
            blocks = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]
            for b in blocks:
                for line in b["lines"]:
                    for s in line["spans"]:
                        if not s["text"].strip():
                            continue
                        fontsizes[round(s["size"])] += len(s["text"].strip())
        print(name, dict(sorted(fontsizes.items())))
        doc.close()