#!/usr/bin/env python3
"""Genera un stream CCITT Group 4 real a partir de texto renderizado.

`input/` no tiene ningún PDF con `CCITTFaxDecode`, así que la prueba de
`raw_image` necesita un fixture propio. El texto se renderiza en 1 bit con
PIL, se codifica Group 4 vía TIFF (el codificador G4 de `fax` en Rust es el
que después decodifica) y se saca la tira cruda, que es exactamente lo que
espera un `/Filter [/CCITTFaxDecode]`.

Uso:
    tools/make_ccitt_fixture.py > rust/tests/golden/ccitt.g4
"""

import io
import struct
import sys

from PIL import Image, ImageDraw, ImageFont

# 1728 columnas, el ancho de referencia del fax, y un texto legible por OCR.
# Se repite para superar el mínimo de 80 caracteres alfanuméricos que exige
# `engine::extract` antes de adjuntar un bloque OCR a una imagen.
TEXT = "HOLA MUNDO 12345"
LINES = 6
WIDTH = 1728
HEIGHT = 256


def g4_stream() -> bytes:
    img = Image.new("1", (WIDTH, HEIGHT), 255)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=32)
    for i in range(LINES):
        draw.text((10, 8 + i * 40), TEXT, fill=0, font=font)

    buf = io.BytesIO()
    img.save(buf, format="TIFF", compression="group4")
    data = buf.getvalue()

    # Cabecera TIFF de 8 bytes; el puntero al IFD está en 4..6.
    offset = struct.unpack("<I", data[4:8])[0]
    count = struct.unpack("<H", data[offset:offset + 2])[0]
    entries = [
        data[offset + 2 + 12 * i: offset + 2 + 12 * (i + 1)]
        for i in range(count)
    ]

    def tag_of(entry):
        return struct.unpack("<H", entry[0:2])[0]

    def value(entry):
        # 3 = SHORT (el valor va en la propia entrada), 4 = LONG.
        kind = struct.unpack("<H", entry[2:4])[0]
        raw = entry[8:10] if kind == 3 else entry[8:12]
        return struct.unpack("<H" if kind == 3 else "<I", raw)[0]

    offsets = next(e for e in entries if tag_of(e) == 273)  # StripOffsets
    if struct.unpack("<I", offsets[4:8])[0] != 1:
        raise SystemExit("tira desplazada: sin soporte")
    pos = value(offsets)
    counts = [e for e in entries if tag_of(e) == 513]  # StripByteCounts
    if not counts:
        return data[pos:]
    return data[pos: pos + value(counts[0])]


if __name__ == "__main__":
    sys.stdout.buffer.write(g4_stream())