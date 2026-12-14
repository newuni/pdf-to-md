"""Dump the rag path's `actual_paths` and `text_rects` per page.

Usage: python3 actual_paths.py input.pdf
"""

import sys


def main() -> int:
    import pymupdf4llm
    import pymupdf4llm.helpers.pymupdf_rag as rag

    pymupdf4llm.use_layout(False)
    source = open(rag.__file__, encoding="utf-8").read()
    marker = "            text_rects = column_boxes("
    if marker not in source:
        raise SystemExit("marker not found")
    source = source.replace(
        marker,
        '            print("PATHS", [tuple(round(v, 2) for v in p["rect"]) for p in parms.actual_paths])\n'
        + marker,
        1,
    )
    marker3 = "            text_rects = column_boxes("
    source = source.replace(
        marker3,
        '            print("ARGS", [tuple(round(v, 2) for v in r) for r in parms.tab_rects0 + parms.vg_clusters0], margins)\n'
        + marker3,
        1,
    )
    marker2 = "        if too_many_graphics and char_density < 20:"
    source = source.replace(
        marker2,
        '        print("CLUSTER", [tuple(round(v, 2) for v in r) for r in parms.vg_clusters0])\n'
        + marker2,
        1,
    )
    namespace = {"__name__": "actual_paths", "__file__": rag.__file__}
    exec(compile(source, rag.__file__, "exec"), namespace)
    original = namespace["column_boxes"]

    def traced(page, **kwargs):
        rects = original(page, **kwargs)
        print(
            "BOXES",
            {k: v for k, v in kwargs.items() if k != "textpage"},
            [tuple(round(v, 2) for v in r) for r in rects],
        )
        return rects

    namespace["column_boxes"] = traced
    namespace["to_markdown"](sys.argv[1], page_separators=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())