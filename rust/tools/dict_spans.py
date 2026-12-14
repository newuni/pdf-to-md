"""Dump pymupdf `get_text("dict")` spans so the Rust text layer can be compared.

Usage: python3 dict_spans.py input.pdf > spans.json
"""

import json
import sys


def main() -> int:
    import fitz

    path = sys.argv[1]
    doc = fitz.open(path)
    pages = []
    for page in doc:
        spans = []
        for block, line, span in _iter(page):
            spans.append(
                {
                    "block": block,
                    "line": line,
                    "span": span,
                    "bbox": [round(v, 4) for v in span["bbox"]],
                    "origin": [round(v, 4) for v in span["origin"]],
                    "font": span["font"],
                    "size": round(span["size"], 4),
                    "flags": span["flags"],
                    "color": span["color"],
                    "text": span["text"],
                }
            )
        pages.append({"number": page.number, "spans": spans})
    json.dump({"pages": pages}, sys.stdout)
    return 0


def _iter(page):
    """Yield (block_no, line_no, span) with pymupdf's own numbering."""
    d = page.get_text("dict")
    for bi, block in enumerate(d["blocks"]):
        if block["type"] != 0:
            continue
        for li, line in enumerate(block["lines"]):
            for span in line["spans"]:
                yield bi, li, span


if __name__ == "__main__":
    raise SystemExit(main())