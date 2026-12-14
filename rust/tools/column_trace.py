"""Dump `column_boxes`' intermediate block rectangles for one page.

Usage: python3 column_trace.py input.pdf page_index
"""

import sys


def main() -> int:
    import pymupdf
    import pymupdf4llm
    from pymupdf4llm.helpers import multi_column

    pymupdf4llm.use_layout(False)
    source = open(multi_column.__file__, encoding="utf-8").read()
    marker = "    nblocks = clean_nblocks(nblocks)"
    source = source.replace(
        marker,
        '    print("MAIN", [tuple(round(v, 2) for v in r) for r in nblocks])\n' + marker,
        1,
    )
    marker = "    nblocks = join_rects_phase3(nblocks, path_rects, cache)"
    source = source.replace(
        marker,
        '    print("PHASE2", [tuple(round(v, 2) for v in r) for r in nblocks])\n' + marker,
        1,
    )
    marker = "    # return identified text bboxes\n    return nblocks"
    if marker not in source:
        raise SystemExit("marker not found")
    source = source.replace(
        marker,
        '    print("PHASES", [tuple(round(v, 2) for v in r) for r in nblocks])\n'
        + marker,
        1,
    )
    marker2 = "    # Sort text bboxes by ascending background"
    source = source.replace(
        marker2,
        '    print("SORTED", [tuple(round(v, 2) for v in r) for r in bboxes])\n'
        + marker2,
        1,
    )
    namespace = {"__name__": "column_trace", "__file__": multi_column.__file__}
    exec(compile(source, multi_column.__file__, "exec"), namespace)

    doc = pymupdf.open(sys.argv[1])
    index = int(sys.argv[2])
    page = doc[index]
    rects = namespace["column_boxes"](
        page,
        paths=[],
        avoid=[pymupdf.Rect(82.59, 448.44, 512.96, 573.08)],
        no_image_text=False,
        ignore_images=False,
        textpage=page.get_textpage(),
    )
    print("RESULT", [tuple(round(v, 2) for v in r) for r in rects])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())