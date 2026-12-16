"""Compare pymupdf's page chars with the Rust stext dump.

Usage: python3 tools/chars_cmp.py input.pdf page_index
"""

import json
import subprocess
import sys


def truth(path, index):
    import pymupdf

    doc = pymupdf.open(path)
    raw = doc[index].get_text("rawdict")
    out = []
    for b in raw["blocks"]:
        if b["type"] != 0:
            continue
        for l in b["lines"]:
            for s in l["spans"]:
                for ch in s["chars"]:
                    out.append(
                        (ch["c"], round(ch["origin"][0], 3), round(ch["origin"][1], 3),
                         round(s["size"], 3), s["font"])
                    )
    return out


def ours(path, index, debug):
    env = dict(**debug)
    proc = subprocess.run(
        ["./target/debug/pdf-to-md", "--backend", "pymupdf4llm", "--no-image-ocr",
         "--force", "convert", path, "/tmp/cmp.md"],
        capture_output=True, text=True, env=env,
    )
    lines = [l for l in proc.stderr.splitlines() if "origin=" in l and "flush" not in l]
    return lines


if __name__ == "__main__":
    print(len(sys.argv))
