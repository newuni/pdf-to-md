#!/usr/bin/env python3
"""Auditoría de paridad 4a: ruta IR frente a ruta `p4l::rag`.

Compara, sobre los mismos PDFs, el Markdown que produce `md` (IR → Markdown,
`src/md.rs`) frente al que produce `convert` hoy (`p4l::rag`), y clasifica la
diferencia en las categorías que importa [005](../wiki/specs/005-markdown.md):
encabezados, estilos inline, listas, tablas GFM, bloques OCR y anclas de
página.

No cambia el backend por defecto de `convert`: sólo mide.

Uso:
    python3 tools/parity4a.py [--pdf DIR] [--sample N]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "rust" / "target" / "debug" / "pdf-to-md"


def run(args: list[str]) -> str:
    out = subprocess.run(args, capture_output=True, text=True, check=True)
    return out.stdout


def md_via(binary: Path, sub: str, pdf: Path) -> str:
    if sub == "md":
        return run([str(binary), "md", str(pdf)])
    dest = Path("/tmp/parity4a-rag.md")
    run([str(binary), "--force", "convert", str(pdf), str(dest)])
    return dest.read_text()


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"[ \t]+", " ", text)


def alnum(text: str) -> int:
    return sum(c.isalnum() for c in text)


def category(text: str) -> dict[str, int]:
    """Cuenta los rasgos de [005] que la ruta produce."""
    return {
        "headers": len(re.findall(r"(?m)^#{1,6} ", text)),
        "bold": len(re.findall(r"\*\*[^*]+\*\*", text)),
        "italic": len(re.findall(r"(?<!\*)\*(?!\*)[^*]+\*(?!\*)", text)),
        "lists": len(re.findall(r"(?m)^\s*(?:[-*+]|\d+\.) ", text)),
        "gfm_rows": len(re.findall(r"(?m)^\|", text)),
        "ocr_blocks": len(re.findall(r"\[OCR_IMAGE ", text)),
        "page_anchors": len(re.findall(r"(?m)^---\s*end of page=\d+\s*---$", text)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default=str(ROOT / "samples"), help="directorio de PDFs")
    ap.add_argument("--sample", type=int, default=0, help="0 = todos")
    args = ap.parse_args()

    pdfs = sorted(Path(args.pdf).glob("*.pdf"))
    if args.sample:
        pdfs = pdfs[: args.sample]
    if not pdfs:
        print(f"sin PDFs en {args.pdf}", file=sys.stderr)
        return 2

    print(f"{'PDF':38s} {'IR alnum':>9s} {'rag alnum':>10s} {'ratio':>6s}  huecos")
    for pdf in pdfs:
        try:
            ir_md = md_via(BIN, "md", pdf)
            rag_md = md_via(BIN, "convert", pdf)
        except Exception as exc:  # noqa: BLE001
            print(f"FALLO {pdf.name}: {exc}", file=sys.stderr)
            continue

        ir, rag = category(ir_md), category(rag_md)
        ir_chars, rag_chars = alnum(norm(ir_md)), alnum(norm(rag_md))
        ratio = ir_chars / rag_chars if rag_chars else 1.0

        gaps = [
            f"{k}:{rag[k] - ir[k]:+d}"
            for k in ir
            if rag[k] != ir[k]
        ]
        print(
            f"{pdf.name[:38]:38s} {ir_chars:9d} {rag_chars:10d} "
            f"{ratio:6.3f}  {' '.join(gaps) or '—'}"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())