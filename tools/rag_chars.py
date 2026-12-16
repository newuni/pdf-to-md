"""Dump pymupdf4llm rag's per-span text for one page.

Usage: python3 rag_chars.py input.pdf [page_index]
"""

import sys


def main() -> int:
    import pymupdf
    from pymupdf4llm.helpers.get_text_lines import get_raw_lines

    doc = pymupdf.open(sys.argv[1])
    index = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    page = doc[index]
    blocks = page.get_text("dict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]
    for _rect, spans in get_raw_lines(page, blocks=blocks):
        for span in spans:
            print(repr(span["text"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())