"""Dump raw chars of the pages that mention a needle, from pymupdf.

Usage: python3 emoji_probe.py input.pdf NEEDLE
"""

import sys


def main() -> int:
    import pymupdf

    doc = pymupdf.open(sys.argv[1])
    needle = sys.argv[2]
    for pno in range(doc.page_count):
        page = doc[pno]
        if needle not in page.get_text():
            continue
        raw = page.get_text("rawdict")
        print(f"--- page {pno}")
        for block in raw["blocks"]:
            if block["type"] != 0:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    text = "".join(ch["c"] for ch in span["chars"])
                    print(f"  font={span['font']!r} size={span['size']} "
                          f"text={text!r}")
                    for ch in span["chars"]:
                        print(f"     {ch['c']!r} origin={ch['origin']} "
                              f"bbox={[round(v, 2) for v in ch['bbox']]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())