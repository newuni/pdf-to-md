"""Print the `hhea`/`head` metrics of every embedded font used on a page.

`pymupdf4llm` takes a character's vertical extent from the font's ascender and
descender, so a subset whose `hhea` disagrees with MuPDF's own reading shows up
as a wrong line bbox. Run:

    python3 rust/tools/hhea_probe.py "input/some.pdf" [page ...]
"""

import sys

import pymupdf


def sfnt_tables(stream):
    """The `(tag, offset)` entries of an sfnt font."""
    count = int.from_bytes(stream[4:6], "big")
    out = {}
    for i in range(count):
        entry = stream[12 + i * 16 : 12 + i * 16 + 16]
        out[entry[0:4]] = int.from_bytes(entry[8:12], "big")
    return out


def main() -> int:
    doc = pymupdf.open(sys.argv[1])
    pages = [int(p) for p in sys.argv[2:]] or range(doc.page_count)
    seen = set()
    for pno in pages:
        for item in doc[pno].get_fonts():
            xref = item[0]
            name = item[3] if len(item) > 3 else item[1]
            if xref in seen:
                continue
            seen.add(xref)
            try:
                _, _, _, stream = doc.extract_font(xref)
            except Exception as exc:  # noqa: BLE001
                print(f"p{pno} {name} xref={xref} error={exc}")
                continue
            if not stream:
                print(f"p{pno} {name} xref={xref} empty")
                continue
            tables = sfnt_tables(stream)
            head = tables.get(b"head")
            hhea = tables.get(b"hhea")
            if head is None or hhea is None:
                print(f"p{pno} {name} xref={xref} tables={sorted(tables)}")
                continue
            upem = int.from_bytes(stream[head + 18 : head + 20], "big")
            asc = int.from_bytes(stream[hhea + 4 : hhea + 6], "big", signed=True)
            desc = int.from_bytes(stream[hhea + 6 : hhea + 8], "big", signed=True)
            print(
                f"p{pno} {name} xref={xref} upem={upem} "
                f"asc={asc / upem:.4f} desc={-abs(desc) / upem:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())