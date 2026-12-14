"""Compare find_tables lines_strict with and without the layout gate.

The rag path calls find_tables(strategy="lines_strict") with use_layout=True,
which restricts line-based candidates by the GNN layout engine's "table" boxes.
The Rust port has no GNN engine, so it must know whether the gate changes
results on our corpus. Prints per PDF: page, gated count, ungated count, and
bboxes of both, so differences can be judged.
"""

import glob
import sys

import pymupdf


def main() -> int:
    for path in sorted(glob.glob(sys.argv[1] or "input/*.pdf")):
        doc = pymupdf.open(path)
        for page in doc:
            gated = page.find_tables(clip=page.rect, strategy="lines_strict")
            ungated = page.find_tables(
                clip=page.rect, strategy="lines_strict", use_layout=False
            )
            g = [(tuple(round(v, 1) for v in t.bbox), t.row_count, t.col_count)
                 for t in gated.tables]
            u = [(tuple(round(v, 1) for v in t.bbox), t.row_count, t.col_count)
                 for t in ungated.tables]
            if g or u:
                mark = "SAME" if g == u else "DIFF"
                print(f"{mark} {path} p{page.number} gated={g} ungated={u}")
        doc.close()
    print("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())