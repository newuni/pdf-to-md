# 008 — Rendimiento

## Presupuestos

Medidos en un M-series (Apple Silicon), build `--release`, sin OCR:

| Operación | Presupuesto |
| --- | --- |
| PDF de texto, por página | ≥ 5 páginas/s |
| PDF escaneado, por página (con OCR) | ≥ 1 página/s |
| Imagen de 1 MP con OCR | ≤ 300 ms |
| Arranque del binario | ≤ 50 ms |

Con OCR activado en un PDF de 20 páginas escaneadas, el total debe quedar por
debajo de 30 s.

## Tamaño

- **REQ-PERF-1**: el binario debe ocupar ≤ 25 MB. Los modelos OCR aportan
  12,21 MB ([004](004-ocr.md)); el resto debe caber en ~13 MB.
- **REQ-PERF-2**: el build en `debug` no debe superar 60 MB (los modelos
  incrustados también pesan en debug).

## Concurrencia

- **REQ-PERF-3**: `batch` debe procesar PDFs en paralelo hasta `--workers`.
- **REQ-PERF-4**: dentro de un PDF, el OCR de las imágenes debe ejecutarse en
  paralelo hasta `--workers`, y el rasterizado de páginas debe solaparse con
  el OCR anterior.

## Medición

- `tools/bench_pdf.rs` y `tools/bench_ocr.rs` emiten páginas/s y ms/imagen.
- Los resultados se anotan en `wiki/status.md` con la fecha y el hardware.

## Validación

- `REQ-PERF-1`: `file` y `ls -l` sobre el binario de release.
- `REQ-PERF-3`: prueba que mide el wall-clock de un batch de 5 PDFs frente a
  la suma secuencial.
