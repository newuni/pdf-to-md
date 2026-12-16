"""Resolve one named resource of a page, to trace a colourspace or font."""

import glob
import sys

import pymupdf

pattern = sys.argv[1]
number = int(sys.argv[2])
key = sys.argv[3]
name = glob.glob(pattern)[0]
doc = pymupdf.open(name)
page = doc[number]
page.remove_rotation()
res = page.get_resources()
for kind, items in res:
    for label, xref, *rest in items:
        if label == key:
            print(kind, label, xref)
            print(doc.xref_object(xref))