#!/usr/bin/env python3
"""Medición REQ-VAL-5 (precisión OCR) sobre samples/scanned-ureta.pdf.

El ground truth es la capa de texto del PDF original del que procede el
raster (input/ureta-funcional-cliente.pdf) más el texto del pie de página 0,
que en el original es una imagen y por eso no aparece en la capa de texto.

Ambas métricas se reportan:
  - CER  = distancia de edición (Levenshtein) / longitud del GT  (REQ-VAL-5)
  - recall = caracteres del GT cubiertos por la alineación

Además se desglosan los caracteres sobrantes del OCR por tramo contiguo de
inserciones, para poder atribuir su origen sin adivinar.
"""

import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import pymupdf as fitz

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "samples" / "scanned-ureta.pdf"
SOURCE = ROOT / "input" / "ureta-funcional-cliente.pdf"
BIN = ROOT / "rust" / "target" / "release" / "pdf-to-md"

# Texto que vive en las imágenes del PDF original y por eso NO está en su capa
# de texto. Verificado OCRizando cada XObject por separado (ocrs, rust/target/
# debug/ocrpng): xref 9 (936x230) la tabla del panel, xref 19 (750x54) la
# barra de plantillas, xref 25 (189x44) el logotipo y xref 12 (1429x493) el pie
# de página 0. La normalización descarta la puntuación, así que sólo importan
# letras y dígitos.
#
# Matiz honesto: este tramo del ground truth se leyó con el mismo OCR que se
# mide, así que sus propios errores no se penalizan. La medición es por tanto
# un límite optimista; la parte exacta es la capa de texto.
IMAGE_TEXT = (
    "Descripcion 07/02/2026 09/02/2026 13/02/2026 15/02/2026 2500 "
    "Maquina Orden Pzas Plano Cliente Restantes "
    "B A33 595420 578 03011 MAIZ ERREKA S COOP Tallar "
    "M7 592180 100 9404 1 LEBHERR AEROSPACE Tallar "
    "TOULOUSE SAS 594370 A 4250 6154701560 ETABLISSEMENTS GEORGES Tallar "
    "RENAULT SAS M1020 592831A 28 0 4P28122 CONDUCTIX WAMPFLER FRANCE Tallar "
    "SAS prerrectificado 592890 10 4P28127 CONDUCTIX WAMPFLER FRANCE Tallar "
    "SOL OFs Activas Sabana Xarfam 18 padres hijos Inventario Almacen Mezcla PowerBI "
    "URETA DTC "
    "TOULOUSE SAS 594370 4750 6154701560 ETABLISSEMENTS GEORGES"
)

KEEP = re.compile(r"[^a-z0-9ñáéíóúü]")


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return KEEP.sub("", text.lower())


# Texto de cada XObject por xref, en el orden en que aparece en la página.
IMAGE_BY_XREF = {
    9: "Descripcion 07/02/2026 09/02/2026 13/02/2026 15/02/2026 2500 "
       "Maquina Orden Pzas Plano Cliente Restantes "
       "B A33 595420 578 03011 MAIZ ERREKA S COOP Tallar "
       "M7 592180 100 9404 1 LEBHERR AEROSPACE Tallar "
       "TOULOUSE SAS 594370 A 4250 6154701560 ETABLISSEMENTS GEORGES Tallar "
       "RENAULT SAS M1020 592831A 28 0 4P28122 CONDUCTIX WAMPFLER FRANCE Tallar "
       "SAS prerrectificado 592890 10 4P28127 CONDUCTIX WAMPFLER FRANCE Tallar",
    19: "SOL OFs Activas Sabana Xarfam 18 padres hijos Inventario Almacen "
        "Mezcla PowerBI",
    25: "URETA DTC",
    12: "TOULOUSE SAS 594370 4750 6154701560 ETABLISSEMENTS GEORGES",
}


def ground_truth() -> str:
    """Ground truth en orden visual: bloques de texto y XObjects intercalados
    por su coordenada vertical, como los lee un OCR de la página rasterizada."""
    src = fitz.open(SOURCE)
    out = []
    for page in src:
        items = []
        for block in page.get_text("blocks"):
            items.append((block[1], block[0], block[4]))
        for xref in sorted({img[0] for img in page.get_images(full=True)}):
            for rect in page.get_image_rects(xref):
                text = IMAGE_BY_XREF.get(xref, "")
                if text:
                    items.append((rect.y0, rect.x0, text))
        items.sort(key=lambda t: (round(t[0], 1), t[1]))
        out.append(" ".join(text for _, _, text in items))
    return "\n".join(out)


def ocr_markdown() -> str:
    import tempfile

    binary = BIN if BIN.exists() else ROOT / "rust" / "target" / "debug" / "pdf-to-md"
    with tempfile.TemporaryDirectory(prefix="pdf-to-md-val5-") as tmp:
        dest = Path(tmp) / "out.md"
        subprocess.run(
            [str(binary), "convert", str(SAMPLE), str(dest)],
            capture_output=True, text=True, check=True,
        )
        out = dest.read_text()
    out = re.sub(r"\[/?OCR_IMAGE[^\]]*\]", "", out)
    out = re.sub(r"<!--[^>]*-->", "", out)
    return re.sub(r"---\s*end of page=\d+\s*---", "", out)


def align(a: str, b: str):
    """Devuelve (dist, igual, sust, borrados_gt, insertados_ocr) y la lista
    de operaciones con backtrace."""
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]),
            )
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            ops.append(("sub" if a[i - 1] != b[j - 1] else "eq", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", i - 1, None))
            i -= 1
        else:
            ops.append(("ins", None, j - 1))
            j -= 1
    ops.reverse()
    eq = sum(1 for o in ops if o[0] == "eq")
    sub = sum(1 for o in ops if o[0] == "sub")
    dele = sum(1 for o in ops if o[0] == "del")
    ins = sum(1 for o in ops if o[0] == "ins")
    return dp[n][m], eq, sub, dele, ins, ops


def extra_runs(gt: str, ocr: str, ops):
    """Agrupa las inserciones en tramos contiguos con su contexto de GT."""
    runs, cur = [], []
    pos = 0
    for kind, gi, oj in ops:
        if kind == "ins":
            cur.append(oj)
        else:
            if cur:
                runs.append(cur)
                cur = []
            pos = gi if gi is not None else pos
    if cur:
        runs.append(cur)
    out = []
    for run in runs:
        lo, hi = min(run), max(run)
        ctx = gt[max(0, lo - 18): lo] + " ⟦" + ocr[lo:hi + 1] + "⟧ " + ocr[hi + 1: hi + 19]
        out.append((hi - lo + 1, ctx))
    return out


def main() -> int:
    gt = norm(ground_truth())
    ocr = norm(ocr_markdown())
    dist, eq, sub, dele, ins, ops = align(gt, ocr)
    n, m = len(gt), len(ocr)
    print(f"GT chars      : {n}")
    print(f"OCR chars     : {m}")
    print(f"Levenshtein   : {dist}")
    print(f"CER (dist/GT) : {dist / n:.3f}   -> precisión {1 - dist / n:.3f}")
    print(f"recall (eq+sub)/GT : {(eq + sub) / n:.3f}")
    print(f"  iguales     : {eq}")
    print(f"  sustituidos : {sub}")
    print(f"  faltan en OCR (del) : {dele}")
    print(f"  sobrantes en OCR (ins) : {ins}")
    print()
    # Contrastar sólo contra la capa de texto, que es exacta: el resto del GT
    # de las imágenes se leyó con el mismo OCR que se mide.
    layer = norm(" ".join(p.get_text() for p in fitz.open(SOURCE)))
    _, eq2, sub2, del2, ins2, _ = align(layer, ocr)
    print(f"sólo capa de texto: GT={len(layer)} recall={(eq2 + sub2) / len(layer):.3f} "
          f"CER={(del2 + sub2 + ins2) / len(layer):.3f} sobrantes={ins2}")
    print()
    print("Tramos de caracteres sobrantes (mayor a menor):")
    for count, ctx in sorted(extra_runs(gt, ocr, ops), key=lambda t: -t[0])[:25]:
        print(f"  {count:4d}  {ctx}")
    return 0


if __name__ == "__main__":
    sys.exit(main())