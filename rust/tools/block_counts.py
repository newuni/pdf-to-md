"""Count the blocks of `extractDICT` per page.

Usage: python3 block_counts.py input.pdf
"""

import sys

import pymupdf


def main() -> int:
    doc = pymupdf.open(sys.argv[1])
    for pno, page in enumerate(doc):
        blocks = page.get_text("dict")["blocks"]
        text = [b for b in blocks if b["type"] == 0]
        print(pno, len(blocks), len(text), sum(len(b["lines"]) for b in text))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
