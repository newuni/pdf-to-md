"""Print the text-showing operators of a page's content stream.

Usage: python3 stream_text.py input.pdf page_index [needle]
"""

import re
import sys


def main() -> int:
    import pymupdf

    doc = pymupdf.open(sys.argv[1])
    page = doc[int(sys.argv[2])]
    needle = sys.argv[3] if len(sys.argv) > 3 else None
    data = page.read_contents().decode("utf-8", "replace")
    # Split on operators, keeping the text-showing ones.
    for m in re.finditer(r"BT(.*?)ET", data, re.S):
        body = m.group(1)
        if needle and needle not in body:
            continue
        print(body[:2000])
        print("---")
    return 0


if __name__ == "__main__":
    sys.exit(main())