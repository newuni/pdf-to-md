"""Print the ToUnicode mappings of every font object, flagging one-to-many.

Usage: python3 tounicode_map.py input.pdf [xref]
"""

import sys


def main() -> int:
    import pymupdf

    doc = pymupdf.open(sys.argv[1])
    only = int(sys.argv[2]) if len(sys.argv) > 2 else None
    for xref in range(1, doc.xref_length()):
        try:
            if doc.xref_get_key(xref, "Subtype") != ("name", "/Type3"):
                continue
        except Exception:
            continue
        if only is not None and xref != only:
            continue
        tu = doc.xref_get_key(xref, "ToUnicode")
        print(f"xref {xref} ToUnicode={tu}")
        if tu[0] != "x":
            continue
        data = doc.xref_stream(int(tu[1][1:])).decode("utf-8", "replace")
        for line in data.splitlines():
            if line.startswith("2"):
                print("   ", line.strip())
    return 0


if __name__ == "__main__":
    sys.exit(main())