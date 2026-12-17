#!/usr/bin/env python3
"""Genera el mini-Tier 2 del golden dataset en `corpus/`.

Un PDF por punto ciego, sin montar un benchmark pesado. No necesita paquetes de
Python: `jbig2` y `qpdf` del sistema, y `urllib` para los descargas.

    python3 tools/make_corpus.py            # los casos locales
    python3 tools/make_corpus.py --remote   # añade arXiv y un 10-K
"""

import pathlib
import re
import subprocess
import sys
import urllib.request

CORPUS = pathlib.Path(__file__).resolve().parent.parent / "corpus"


def run(cmd, cwd=None):
    """Lanza un comando y avisa si falla."""
    proc = subprocess.run(cmd, capture_output=True, cwd=cwd)
    if proc.returncode not in (0, 3):
        sys.exit(f"falló {' '.join(map(str, cmd))}: {proc.stderr.decode()[:200]}")
    return proc.stdout


def write_pdf(path, body, trailer_extra=""):
    """Escribe un PDF de una página con el `body` dado."""
    path.write_bytes(body)


def xref_pdf(objects, page_obj, contents_obj, width, height):
    """Monta un PDF de una página con tabla xref real."""
    pass


def jbig2_pdf(seg: bytes, pages: int) -> bytes:
    """Un PDF con `pages` páginas que comparten el mismo XObject JBIG2.

    Compartir el xref es lo que comprueba que el aviso de stderr sale una vez por
    objeto y no una por página.
    """
    out = bytearray(b"%PDF-1.4\n")
    kids = " ".join(f"{3 + i} 0 R" for i in range(pages))
    out += f"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n".encode()
    out += f"2 0 obj << /Type /Pages /Kids [{kids}] /Count {pages} >> endobj\n".encode()
    for i in range(pages):
        out += (
            f"{3 + i} 0 obj << /Type /Page /Parent 2 0 R "
            f"/MediaBox [0 0 {612 + 2 * i} 792] "
            f"/Resources << /XObject << /Im1 100 0 R >> >> "
            f"/Contents {10 + i} 0 R >> endobj\n"
        ).encode()
    for i in range(pages):
        out += (
            f"{10 + i} 0 obj << /Length 60 >>\nstream\n"
            f"q 1 0 0 1 40 400 cm /Im1 Do Q\nendstream\nendobj\n"
        ).encode()
    out += (
        f"100 0 obj << /Type /XObject /Subtype /Image "
        f"/Width 800 /Height 300 /ColorSpace /DeviceGray "
        f"/BitsPerComponent 1 /Filter [/JBIG2Decode] /Length {len(seg)} >>\nstream\n"
    ).encode()
    out += seg
    out += b"\nendstream\nendobj\n"
    out += b"trailer << /Size 101 /Root 1 0 R >>\nstartxref\n0\n%%EOF\n"
    return bytes(out)


REMOTOS = [
    ("arxiv-dos-columnas.pdf", "https://arxiv.org/pdf/1706.03762"),
    ("irs-100-paginas.pdf", "https://www.irs.gov/pub/irs-prior/i1040gi--2023.pdf"),
]


def download(url, dest):
    """Descarga un PDF sin dependencias externas."""
    urllib.request.urlretrieve(url, dest)
    return dest.stat().st_size


def main(remote):
    CORPUS.mkdir(exist_ok=True)

    # 1. JBIG2 real: bitmap escaneado codificado con `jbig2 -p`.
    src = pathlib.Path("/tmp/jbig2-src.pgm")
    if not src.exists():
        sys.exit("falta /tmp/jbig2-src.pgm; genera el bitmap escaneado")
    # `jbig2` sólo abre el fichero con una ruta relativa al directorio de trabajo.
    seg = run(["jbig2", "-p", src.name], cwd=src.parent)
    (CORPUS / "jbig2-escaneo.pdf").write_bytes(jbig2_pdf(seg, pages=2))
    print(f"jbig2-escaneo.pdf  {len(seg)} bytes de segmento")

    # 2. Cifrado owner-only y user password sobre un PDF del corpus real.
    base = CORPUS.parent / "input" / "arando-circulos-confianza.pdf"
    if base.exists():
        run([
            "qpdf", "--encrypt", "ownerpass", "", "256", "--allow-insecure",
            "--", str(base), str(CORPUS / "owner-only.pdf"),
        ])
        run([
            "qpdf", "--encrypt", "userpass", "ownerpass", "256", "--",
            str(base), str(CORPUS / "user-password.pdf"),
        ])
        print("owner-only.pdf y user-password.pdf")

    if remote:
        for name, url in REMOTOS:
            size = download(url, CORPUS / name)
            print(f"{name}  {size} bytes")

    print(f"corpus en {CORPUS}")


if __name__ == "__main__":
    main("--remote" in sys.argv)