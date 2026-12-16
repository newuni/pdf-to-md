"""Ground truth for the Rust `get_drawings` port.

Print, for every input PDF, the fields `make_edges` and `clean_graphics` read
from `page.get_drawings()`: the path rect, its type, fill and stroke colour,
line width, the `closePath` flag and every item.

Usage: python3 drawings_probe.py input/*.pdf [--limit N]
"""

import glob
import sys

import pymupdf


def fmt_point(p):
    if hasattr(p, "x"):
        return "(%.2f, %.2f)" % (p.x, p.y)
    # A shading quad holds four corners; print its bounding box.
    q = list(p)
    xs = [c.x for c in q]
    ys = [c.y for c in q]
    return "(%.2f, %.2f, %.2f, %.2f)" % (min(xs), min(ys), max(xs), max(ys))


def fmt_item(item):
    kind = item[0]
    if kind == "re":
        r = item[1]
        return "re %s" % fmt_rect(r)
    if kind == "l":
        return "l %s %s" % (fmt_point(item[1]), fmt_point(item[2]))
    if kind == "c":
        return "c " + " ".join(fmt_point(p) for p in item[1:])
    if kind == "qu":
        return "qu " + " ".join(fmt_point(p) for p in item[1:])
    if kind == "h":
        return "h"
    return kind


def fmt_rect(r):
    return "(%.2f, %.2f, %.2f, %.2f)" % (r.x0, r.y0, r.x1, r.y1)


def color(c):
    if c is None:
        return "None"
    return "(%s)" % ", ".join("%.3f" % v for v in c)


def summary(argv):
    """One line per PDF: pages, drawings and a hash of every record.

    Keeps the golden file small even for PDFs with millions of paths.
    """
    import hashlib

    for pattern in argv:
        for name in sorted(glob.glob(pattern)):
            doc = pymupdf.open(name)
            h = hashlib.sha256()
            count = 0
            for pno, page in enumerate(doc):
                page.remove_rotation()
                for p in page.get_drawings():
                    h.update(record(name, pno, p).encode())
                    count += 1
            print("%s pages=%d drawings=%d sha=%s" % (name, len(doc), count, h.hexdigest()))
            doc.close()
    return 0


def record(name, pno, p):
    """The probe's text for one path."""
    out = "%s p%d type=%s width=%.2f close=%s fill=%s color=%s\n" % (
        name,
        pno,
        p["type"],
        p["width"] or 0.0,
        p.get("closePath"),
        color(p.get("fill")),
        color(p.get("color")),
    )
    out += "  rect %s\n" % fmt_rect(pymupdf.Rect(p["rect"]))
    for item in p["items"]:
        out += "  item %s\n" % fmt_item(item)
    return out


def main() -> int:
    limit = None
    argv = sys.argv[1:]
    if "--limit" in argv:
        i = argv.index("--limit")
        limit = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    if "--summary" in argv:
        argv.remove("--summary")
        return summary(argv)
    shown = 0
    for pattern in argv:
        for name in sorted(glob.glob(pattern)):
            doc = pymupdf.open(name)
            for pno, page in enumerate(doc):
                page.remove_rotation()
                for p in page.get_drawings():
                    if limit is not None and shown >= limit:
                        return 0
                    shown += 1
                    sys.stdout.write(record(name, pno, p))
            doc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())