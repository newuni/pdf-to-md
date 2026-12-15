"""Compare pymupdf's page chars with the Rust stext char dump.

pymupdf only exists in the Docker image and the Rust binary only on the host,
so the comparison runs in two steps:

    docker run ... pdf-to-md:full rust/tools/chars_diff.py truth input.pdf 0 \
        > /tmp/truth.json
    python3 rust/tools/chars_diff.py cmp /tmp/truth.json input.pdf 0
"""

import json
import os
import re
import subprocess
import sys

def dump(path, index):
    """pymupdf's chars of one page, in reading order."""
    import pymupdf

    doc = pymupdf.open(path)
    raw = doc[index].get_text("rawdict")
    out = []
    for b in raw["blocks"]:
        if b["type"] != 0:
            continue
        for line in b["lines"]:
            for s in line["spans"]:
                for ch in s["chars"]:
                    out.append(ch["c"])
    return out


def ours(path, index):
    """The Rust stext chars of the same page."""
    env = dict(
        os.environ,
        PDF_TO_MD_RAG_DEBUG="1",
        PDF_TO_MD_RAG_RAW="1",
        PDF_TO_MD_RAG_PAGES=str(index),
    )
    proc = subprocess.run(
        ["./target/debug/pdf-to-md", "--backend", "pymupdf4llm", "--no-image-ocr",
         "--force", "convert", path, "/tmp/chars_diff.md"],
        capture_output=True, text=True, env=env,
    )
    out = []
    for line in proc.stderr.splitlines():
        m = re.match(r"\s+raw b\d+l\d+ n=\d+ \"(.*)\"$", line)
        if m:
            out.extend(list(m.group(1)))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "truth":
        print(json.dumps(dump(sys.argv[2], int(sys.argv[3]))))
        sys.exit(0)

    truth_path, path, index = sys.argv[2], sys.argv[3], int(sys.argv[4])
    with open(truth_path) as fh:
        a = json.load(fh)
    # The Rust dump covers every page; page 0 comes first.
    b = ours(path, index)[: len(a)]
    print("truth=%d ours=%d" % (len(a), len(b)))
    for i in range(max(len(a), len(b))):
        ca = a[i] if i < len(a) else None
        cb = b[i] if i < len(b) else None
        if ca != cb:
            print("first mismatch at %d: truth=%r ours=%r" % (i, ca, cb))
            print("truth[%d:%d]=%r" % (i, i + 12, a[i:i + 12]))
            print("ours [%d:%d]=%r" % (i, i + 12, b[i:i + 12]))
            break
    else:
        print("identical")