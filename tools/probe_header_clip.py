"""Ground truth for `_get_header`'s clip semantics.

Creates a page with text at known positions and asks pymupdf for the spans a
clip keeps, both for `get_text("dict")` and `get_text("words")`, so the Rust
port can copy the containment rule instead of guessing it.
"""

import pymupdf

doc = pymupdf.Document()
page = doc.new_page()

# Three lines of text, each with one span.
for i, (x, y) in enumerate([(50, 50), (50, 100), (50, 150)]):
    page.insert_text((x, y), f"line{i}", fontsize=10)

page.insert_text((200, 50), "right", fontsize=10)

CASES = [
    # A clip that cuts the first line in two.
    (pymupdf.Rect(0, 0, 100, 200), "cuts the first line horizontally"),
    (pymupdf.Rect(0, 40, 612, 120), "keeps the first two lines"),
    (pymupdf.Rect(0, 0, 612, 500), "keeps everything"),
    (pymupdf.Rect(0, 55, 612, 105), "cuts the first and last lines"),
]

for rect, why in CASES:
    blocks = page.get_text("dict", clip=rect, flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]
    spans = [
        (s["text"], tuple(round(v, 2) for v in s["bbox"]))
        for b in blocks
        for line in b["lines"]
        for s in line["spans"]
    ]
    words = [
        (w[4], tuple(round(v, 2) for v in w[:4]))
        for w in page.get_text("words", clip=rect)
    ]
    print(f"clip={tuple(round(v, 1) for v in rect)} ({why})")
    print(f"  spans={spans}")
    print(f"  words={words}")

print("TEXTFLAGS_TEXT =", pymupdf.TEXTFLAGS_TEXT)