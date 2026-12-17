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
import tempfile
import urllib.request

CORPUS = pathlib.Path(__file__).resolve().parent.parent / "corpus"


def scan_bitmap(width: int = 800, height: int = 300) -> bytes:
    """Un PGM P4 determinista que simula una página escaneada.

    Se genera en vez de leerse de `/tmp`: el bitmap era la única entrada del script
    que vivía fuera del reposorio, así que con un reinicio el corpus dejaba de ser
    reproducible en un clon nuevo. Determinista para que el segmento JBIG2 salga
    idéntico entre ejecuciones.
    """
    rows = []
    for y in range(height):
        row = bytearray()
        for x in range(width):
            # Un margen blanco y luego bandas de "texto" cada 14 píxeles, con los
            # huecos derivados de las coordenadas: sin azar, sin dos ejecuciones
            # distintas.
            in_band = 20 < y < height - 20 and (y - 20) % 14 < 9
            dark = in_band and (x * 7 + y * 13) % 11 < 4
            row.append(0x00 if dark else 0xFF)
        rows.append(bytes(row))
    header = f"P4\n{width} {height}\n255\n".encode()
    return header + b"".join(rows)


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


def soft_hyphen_pdf() -> bytes:
    """Un PDF con guiones blandos (U+00AD) y un guion real como contraste.

    Los 22 PDFs reales de `input/` no tienen ni un U+00AD, así que la rama del guion
    blando en `md.rs` no tenía ningún caso que la exercite.

    El `/ToUnicode` es imprescindible: `lopdf` mapea WinAnsi `0xAD` a
    `Glyph::hyphen`, no a U+00AD (`encodings/mappings.rs` de lopdf 0.48), así que
    sólo la ruta del CMap produce un guion blando genuino.

    Dos pares caen en líneas distintas del mismo bloque: `manufac\\xAD` + `turing`
    debe unirse sin guion siempre, y `multi-` + `plicative` debe quedar partida
    porque la forma unida no aparece en el documento.
    """
    cmap = (
        b"/CIDInit /ProcSet findresource begin\n"
        b"12 dict begin\nbegincmap\n"
        b"/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n"
        b"1 begincodespacerange\n<00><FF>\nendcodespacerange\n"
        b"1 beginbfrange\n<20><7E>[<0020>]\nendbfrange\n"
        b"2 beginbfchar\n<AD><00AD>\n<2E><002E>\nendbfchar\n"
        b"endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
    )
    stream = (
        b"BT /F1 12 Tf 1 0 0 1 72 700 Tm (manufac\\255) Tj "
        b"1 0 0 1 72 680 Tm (turing) Tj "
        b"1 0 0 1 72 640 Tm (multi-) Tj "
        b"1 0 0 1 72 620 Tm (plicative) Tj ET"
    )
    out = bytearray(b"%PDF-1.4\n")
    out += b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
    out += b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
    out += (
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >> endobj\n"
    )
    out += f"4 0 obj << /Length {len(stream)} >>\nstream\n".encode()
    out += stream
    out += b"\nendstream\nendobj\n"
    out += f"6 0 obj << /Length {len(cmap)} >>\nstream\n".encode()
    out += cmap
    out += b"\nendstream\nendobj\n"
    out += (
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
        b"/Encoding /WinAnsiEncoding /ToUnicode 6 0 R >> endobj\n"
    )
    out += b"trailer << /Size 7 /Root 1 0 R >>\nstartxref\n0\n%%EOF\n"
    return bytes(out)


def signed_pliego_pdf() -> bytes:
    """Un pliego con sello en Form XObject, banda lateral rotada y update incremental.

    Ninguno de los 23 PDFs de `input/` está firmado electrónicamente (0 `/Type /Sig`),
    así que los tres mecanismos que suelen venir con un pliego de BOE o PLACSP se
    exercising aquí de forma sintética:

    - un **Form XObject transformado** con el sello, que es donde el IR puede omitir o
      duplicar un bloque;
    - una **banda lateral rotada 90°** con el CSV de verificación, donde el ordenamiento
      `(y0, x0)` puede mezclar el texto del sello con el cuerpo;
    - un **update incremental** que sobrescribe el stream del contenido, para comprobar
      que `engine::bind` lee la revisión final y no la primera.
    """
    body = (
        b"BT /F1 11 Tf 1 0 0 1 72 700 Tm (Pliego: suministro y mantenimiento.) Tj "
        b"1 0 0 1 72 660 Tm (Importe: 12.480,00 EUR. CPV 50310000.) Tj "
        b"1 0 0 1 72 620 Tm (Lote 1. Adjudicatario: Ejemplo SL. NIF B12345678.) Tj "
        # La banda de verificación, rotada 90 grados en el margen.
        b"0 1 -1 0 540 200 Tm (CSV: 8a3f1c. Fecha: 01/02/2024.) Tj ET"
    )
    seal = b"q 1 0 0 1 0 0 cm /SealForm Do Q"
    seal_stream = b"BT /F1 9 Tf 1 0 0 1 10 10 Tm (SELLO ELECTRONICO) Tj ET"

    def section(objects: dict, streams: dict) -> bytes:
        """Una sección del fichero con su tabla xref y los offsets correctos.

        `objects` son diccionarios; `streams` son objetos stream, que en PDF son la
        forma de un Form XObject: el dict del stream *es* su diccionario, no un objeto
        aparte con `/Contents`.
        """
        out = bytearray()
        offsets = {}
        for num in sorted(objects):
            offsets[num] = len(out)
            out += f"{num} 0 obj\n".encode()
            out += objects[num]
            out += b"\nendobj\n"
        for num, (dict_bytes, stream) in streams.items():
            offsets[num] = len(out)
            out += f"{num} 0 obj\n".encode()
            out += dict_bytes
            out += f" /Length {len(stream)} >>\nstream\n".encode()
            out += stream
            out += b"\nendstream\nendobj\n"
        xref_at = len(out)
        out += b"xref\n0 " + str(len(objects) + len(streams)).encode() + b"\n"
        out += b"0000000000 65535 f \n"
        for num in sorted(offsets):
            out += f"{offsets[num]:010d} 00000 n \n".encode()
        out += b"trailer << /Size " + str(len(objects) + len(streams)).encode()
        out += b" /Root 1 0 R >>\n"
        return bytes(out), xref_at

    base_objects = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        3: (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 5 0 R >> /XObject << /SealForm 6 0 R >> >> "
            b"/Contents 4 0 R >>"
        ),
        5: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    base_streams = {
        4: (b"<<", body),
        6: (
            b"<< /Type /XObject /Subtype /Form /BBox [0 0 120 40] /FormType 1 "
            b"/Resources << /Font << /F1 5 0 R >> >>",
            seal_stream,
        ),
    }
    base, _ = section(base_objects, base_streams)
    # El update incremental añade el sello al contenido. Que las dos revisiones difieran
    # de forma observable es lo que comprueba que `engine::bind` lee la final: si viera la
    # primera, el texto del sello no aparecería.
    incremental, inc_xref = section({}, {4: (b"<<", body + b" " + seal)})

    out = bytearray(b"%PDF-1.4\n")
    out += base
    out += b"%%EOF\n"
    out += incremental
    out += b"%%EOF\n"
    out += f"startxref\n{len(base) + 6 + inc_xref}\n".encode()
    out += b"%%EOF\n"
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
    bitmap = scan_bitmap()
    with tempfile.TemporaryDirectory() as tmp:
        src = pathlib.Path(tmp) / "scan.pgm"
        src.write_bytes(bitmap)
        # `jbig2` sólo abre el fichero con una ruta relativa al directorio de trabajo.
        seg = run(["jbig2", "-p", src.name], cwd=tmp)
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

    # 3. Guiones blandos: la rama de U+00AD en `md.rs` no tenía ningún caso real.
    (CORPUS / "guion-blando.pdf").write_bytes(soft_hyphen_pdf())
    print("guion-blando.pdf")

    # 4. Pliego firmado: sello en Form XObject, banda rotada y update incremental.
    (CORPUS / "pliego-firmado.pdf").write_bytes(signed_pliego_pdf())
    print("pliego-firmado.pdf")

    if remote:
        for name, url in REMOTOS:
            size = download(url, CORPUS / name)
            print(f"{name}  {size} bytes")

    print(f"corpus en {CORPUS}")


if __name__ == "__main__":
    main("--remote" in sys.argv)