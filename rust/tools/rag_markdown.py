"""Dump the pymupdf4llm *rag* path markdown for a PDF.

The Docker image ships the GNN layout engine, so `to_markdown` defaults to the
layout path. This harness forces the pure-heuristic rag path, which is what the
Rust port reproduces.

Usage: python3 rag_markdown.py input.pdf [output.md]
"""

import sys


def main() -> int:
    import pymupdf4llm

    pymupdf4llm.use_layout(False)
    md = pymupdf4llm.to_markdown(sys.argv[1], page_separators=True)
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", encoding="utf-8") as fh:
            fh.write(md)
    else:
        sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())