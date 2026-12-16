"""Dump the font resources a page uses, so the Rust text layer can be scoped.

Usage: python3 font_info.py input.pdf
"""

import sys


def main() -> int:
    import pymupdf

    doc = pymupdf.open(sys.argv[1])
    seen = {}
    for page in doc:
        for font in page.get_fonts(full=True):
            xref, name, typ, _ext, _enc = font[:5]
            key = (xref, name, typ)
            if key in seen:
                continue
            obj = doc.xref_object(xref, compressed=True)
            seen[key] = obj
    for (xref, name, typ), obj in seen.items():
        print(f"--- xref={xref} name={name} type={typ}")
        print(obj)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())