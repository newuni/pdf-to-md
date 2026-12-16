#!/usr/bin/env python3
"""Harness de validación (REQ-VAL-4).

Para cada PDF de `samples/`:
  1. ejecuta el binario Rust (`pdf-to-md convert`) y recoge su Markdown;
  2. ejecuta el oráculo `pymupdf4llm` y recoge su Markdown;
  3. normaliza ambos (NFKC, colapsa espacios) y mide la completitud de texto:
     caracteres del Rust / caracteres del oráculo.

Uso:
  python3 tools/harness.py [--bin RUTA] [--threshold 0.99] [--pdf PDF]

El binario Rust se busca en `rust/target/release/pdf-to-md` por defecto.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = ROOT / "rust" / "target" / "release" / "pdf-to-md"


ANCHOR = re.compile(
    r"(?:<!--\s*page=\d+\s*-->|---\s*end of page=\d+\s*---)"
)


def normalize(text: str) -> str:
    """NFKC y colapsa espacios, como `cleanup::normalize_for_match`.

    Las anclas de página se quitan antes: el oráculo `pymupdf4llm` no las
    emite y su formato tampoco es objetivo (`000-vision`), así que sólo se
    compara el texto.
    """
    text = ANCHOR.sub("", text)
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def alnum_count(text: str) -> int:
    return sum(c.isalnum() for c in text)


def run_rust(binary: Path, pdf: Path) -> str:
    out = subprocess.run(
        [str(binary), "--force", "convert", str(pdf), "/tmp/harness-out.md"],
        capture_output=True, text=True, check=True,
    )
    return Path("/tmp/harness-out.md").read_text()


def run_oracle(pdf: Path) -> str:
    import pymupdf4llm

    return pymupdf4llm.to_markdown(str(pdf))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(DEFAULT_BIN))
    ap.add_argument("--threshold", type=float, default=0.99)
    ap.add_argument("--pdf", action="append", help="PDFs concretos (repetible)")
    args = ap.parse_args()

    binary = Path(args.bin)
    if not binary.exists():
        print(f"binario no encontrado: {binary}", file=sys.stderr)
        return 2

    pdfs = [Path(p) for p in args.pdf] if args.pdf else sorted(
        (ROOT / "samples").glob("*.pdf")
    )
    if not pdfs:
        print("sin PDFs en samples/", file=sys.stderr)
        return 2

    npass = nfail = 0
    for pdf in pdfs:
        try:
            rust_md = run_rust(binary, pdf)
            oracle_md = run_oracle(pdf)
        except Exception as exc:  # noqa: BLE001
            print(f"FALLO {pdf.name}: {exc}", file=sys.stderr)
            nfail += 1
            continue

        rust_chars = alnum_count(normalize(rust_md))
        oracle_chars = alnum_count(normalize(oracle_md))
        if oracle_chars == 0:
            # Escaneo puro: el oráculo no saca texto; la completitud es
            # trivial y lo que importa es el OCR (REQ-VAL-5), pendiente.
            ratio = 1.0
            note = f"OCR={rust_chars} (oráculo 0, REQ-VAL-5 pendiente)"
        else:
            ratio = rust_chars / oracle_chars
            note = f"{ratio:.3f}"
        ok = ratio >= args.threshold
        npass += ok
        nfail += not ok
        print(f"{'PASS' if ok else 'FAIL'} {pdf.name}: {note}")

    print(f"pass={npass} fail={nfail}")
    return 0 if nfail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())