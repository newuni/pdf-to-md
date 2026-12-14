"""Dump the content stream of one page, to trace how a colour is set."""

import glob
import sys

import pymupdf

pattern = sys.argv[1]
number = int(sys.argv[2])
name = glob.glob(pattern)[0]
doc = pymupdf.open(name)
page = doc[number]
page.remove_rotation()
doc = pymupdf.open(name)
page = doc[number]
page.remove_rotation()
for xref in page.get_contents():
    print(doc.xref_stream(xref).decode("utf-8", "replace"))