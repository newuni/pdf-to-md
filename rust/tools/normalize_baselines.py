"""Apply the Python CLI's post-processing to the rag baselines.

`tools/rag_markdown.py` dumps `pymupdf4llm.to_markdown` raw, while the Rust
binary reproduces `pdf_to_md.cli.convert_with_pymupdf4llm`, which additionally
strips the advisory, folds newlines, applies NFKC and trims. Comparing the two
as-is flags every ellipsis and ligature as a difference, so this script writes
the same post-processed copies the Rust output can be compared against.

Usage: python3 normalize_baselines.py [baseline_dir] [output_dir]
"""

import pathlib
import re
import sys
import unicodedata


def main() -> int:
    src = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/rs-baselines")
    dst = pathlib.Path(sys.argv[2] if len(sys.argv) > 2 else "/tmp/rs-baselines-cli")
    dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(src.glob("*.md")):
        md = path.read_text(encoding="utf-8")
        md = re.sub(
            r"\A\s*Consider using the pymupdf_layout package for a greatly "
            r"improved page layout analysis\.\s*\n",
            "",
            md,
        )
        md = md.replace("\r\n", "\n").replace("\r", "\n")
        md = unicodedata.normalize("NFKC", md)
        md = re.sub(r"[ \t]+(\n)", r"\1", md)
        md = md.strip()
        if md:
            md += "\n"
        (dst / path.name).write_text(md, encoding="utf-8")
    print(f"{len(list(src.glob('*.md')))} baselines in {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())