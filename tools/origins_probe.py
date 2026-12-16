"""Ground truth for the char origins of a page: pymupdf's own coordinates.

Usage: python3 origins_probe.py input.pdf [n]
"""

import sys

import pymupdf


def main() -> int:
    doc = pymupdf.open(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    page = doc[0]
    page.remove_rotation()
    counts = 0
    for block in page.get_text("rawdict", flags=pymupdf.TEXTFLAGS_TEXT)["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                for ch in span["chars"]:
                    print(f"{ch['c']!r} {span['origin'][0]:.4f} {span['origin'][1]:.4f}")
                    counts += 1
                    if counts >= n:
                        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())