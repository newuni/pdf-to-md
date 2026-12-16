"""Ground truth for `page.get_links()` on the rag path.

The Rust port reproduces `parms.links`, the URI links of a page, so this dumps
each link's hot area and URI next to the raw `/Annots` entry that produced it.

Usage: python3 links_probe.py "input/*.pdf"
"""

import glob
import sys

import pymupdf


def main() -> int:
    for name in sorted(glob.glob(sys.argv[1])):
        doc = pymupdf.open(name)
        print(f"FILE {name}")
        for page in doc:
            links = [
                l
                for l in page.get_links()
                if l["kind"] == pymupdf.LINK_URI
            ]
            if not links:
                continue
            print(f"  PAGE {page.number} rect={tuple(page.rect)}")
            for link in links:
                print(
                    f"    from={tuple(link['from'])} uri={link['uri']!r} "
                    f"keys={sorted(link)}"
                )
        doc.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())