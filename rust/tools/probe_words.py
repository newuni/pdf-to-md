"""Ground truth for the Rust `words` module: run pymupdf's own WordExtractor.

Prints one JSON object per case so the Rust tests can be checked against it.
"""

import json

import pymupdf.table as T


def char(c, x0, top=0.0, *, size=10.0, asc=0.8, dsc=-0.2, upright=True, matrix=(1, 0, 0, 1)):
    """One `make_chars` record, with the derived fields Python computes."""
    line_ascent = size * (asc / (asc - dsc) if asc - dsc > 0 else 0.8)
    return {
        "text": c,
        "x0": x0,
        "x1": x0 + size * 0.5,
        "top": top,
        "bottom": top + size,
        "doctop": top,
        "line_top": top - line_ascent,
        "upright": upright,
        "matrix": matrix,
        "fontname": "F",
        "size": size,
        "bold": False,
    }


def run(chars, **kw):
    ex = T.WordExtractor(**kw)
    words = ex.extract_words(chars)
    return [
        {
            "text": w["text"],
            "rotation": w["rotation"],
            "direction": w["direction"],
            "x0": round(w["x0"], 6),
            "x1": round(w["x1"], 6),
            "top": round(w["top"], 6),
        }
        for w in words
    ]


cases = {}

# 1. One word: two characters close together.
cases["close"] = run([char("a", 0), char("b", 4)])
# 2. Two words: the gap exceeds x_tolerance.
cases["gap"] = run([char("a", 0), char("b", 10)])
# 3. A blank character always ends a word.
cases["blank"] = run([char("a", 0), char(" ", 4), char("b", 8)])
# 4. A line jump ends a word even without a gap.
cases["line"] = run([char("a", 0, 0), char("b", 0, 20)])
# 5. Ligatures expand.
cases["lig"] = run([char("a", 0), char("b", 4), char("ﬁ", 8)])
# 6. Rotated 90: matrix (0, 1, -1, 0).
cases["rot90"] = run(
    [
        char("a", 0, 0, upright=False, matrix=(0, 1, -1, 0)),
        char("b", 0, 10, upright=False, matrix=(0, 1, -1, 0)),
    ]
)
# 7. Rotated 270: matrix (0, -1, 1, 0).
cases["rot270"] = run(
    [
        char("a", 0, 0, upright=False, matrix=(0, -1, 1, 0)),
        char("b", 0, 10, upright=False, matrix=(0, -1, 1, 0)),
    ]
)
# 8. Rotated 180: matrix (-1, 0, 0, -1).
cases["rot180"] = run(
    [
        char("a", 0, 0, upright=False, matrix=(-1, 0, 0, -1)),
        char("b", 0, 10, upright=False, matrix=(-1, 0, 0, -1)),
    ]
)
# 9. extract_text over two lines.
cases["text"] = T.extract_text(
    [char("a", 0, 0), char("b", 4, 0), char("c", 0, 20), char("d", 4, 20)]
)
# 10. extract_text over a rotated cell.
cases["text90"] = T.extract_text(
    [
        char("a", 0, 0, upright=False, matrix=(0, 1, -1, 0)),
        char("b", 0, 10, upright=False, matrix=(0, 1, -1, 0)),
    ]
)

print(json.dumps(cases, ensure_ascii=False, indent=1))