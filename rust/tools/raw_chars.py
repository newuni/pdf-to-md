"""Dump pymupdf's per-character origins and bboxes, as JSON.

Usage: python3 raw_chars.py input.pdf [page_index]
"""

import json
import sys


def main() -> int:
    import pymupdf

    doc = pymupdf.open(sys.argv[1])
    index = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    page = doc[index]
    raw = page.get_text("rawdict")
    chars = []
    for block in raw["blocks"]:
        if block["type"] != 0:
            continue
        for line in block["lines"]:
            for span in line["spans"]:
                for ch in span["chars"]:
                    chars.append(
                        {
                            "c": ch["c"],
                            "origin": ch["origin"],
                            "bbox": ch["bbox"],
                            "font": span["font"],
                            "size": span["size"],
                            "flags": span["flags"],
                        }
                    )
    print(json.dumps({"page": index, "chars": chars}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())