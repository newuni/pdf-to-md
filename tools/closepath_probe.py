"""Ground truth for the closepath and re-collapse rules of `get_drawings`.

Builds one-page PDFs holding a single raw content stream, so the path
operators reach MuPDF untouched.
"""

import pymupdf

CASES = [
    ("m l", "0 0 m\n1 1 l\nS\n"),
    ("m l l", "0 0 m\n1 1 l\n2 0 l\nS\n"),
    ("m lll h", "0 0 m\n10 0 l\n10 10 l\n0 10 l\nh\nS\n"),
    ("m llll h", "0 0 m\n10 0 l\n10 10 l\n0 10 l\n0 0 l\nh\nS\n"),
    ("m llll no h", "0 0 m\n10 0 l\n10 10 l\n0 10 l\n0 0 l\nS\n"),
    ("re", "0 0 10 10 re\nS\n"),
]


def build(stream):
    """One page whose only content is `stream`."""
    data = stream.encode()
    return (
        b"%PDF-1.4\n"
        b"1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
        b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
        b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]"
        b"/Contents 4 0 R>>endobj\n"
        b"4 0 obj<</Length " + str(len(data)).encode() + b">>\nstream\n" + data + b"\nendstream\n"
        b"endobj\n"
        b"trailer<</Size 5/Root 1 0 R>>\n"
        b"%%EOF"
    )


for name, stream in CASES:
    doc = pymupdf.open("pdf", build(stream))
    page = doc[0]
    for d in page.get_drawings():
        items = [
            (i[0], tuple((p.x, p.y) for p in i[1])) if i[0] == "qu" else i
            for i in d["items"]
        ]
        print(name, "|", d["type"], d["closePath"], items)