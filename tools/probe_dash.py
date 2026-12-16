import pymupdf
import pymupdf4llm
from pymupdf4llm.helpers.get_text_lines import get_raw_lines
doc = pymupdf.open("input/mb-0emails.pdf")
page = doc[0]
blocks = [b for b in page.get_text("dict")["blocks"] if b["type"] == 0]
lines = get_raw_lines(blocks=blocks, clip=page.rect, tolerance=3, ignore_invisible=True)
for rect, spans in lines:
    text = "".join(s["text"] for s in spans)
    if "baita gai" in text:
        print("RECT", tuple(round(v, 2) for v in rect))
        for s in spans:
            print("  span", s["block"], s["line"], repr(s["text"][-20:]), tuple(round(v, 2) for v in s["bbox"]))
