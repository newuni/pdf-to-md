# 001 — Arquitectura

## Capas

```
            ┌────────────────────────────────────────────┐
 PDF ─────▶ │ engine  (pdfium)  →  PageRaw               │
            ├────────────────────────────────────────────┤
            │ ir      (Document/Page/Block/Image/Table)  │
            ├────────────────────────────────────────────┤
            │ ocr     (ocrs, modelos empaquetados)       │
            ├────────────────────────────────────────────┤
            │ md      (Markdown para LLM)                │
            └────────────────────────────────────────────┘
                              │
                             cli
```

Regla de dependencia: cada capa solo conoce a la inferior. `engine` no sabe
nada de Markdown; `md` no sabe nada de pdfium. El contrato entre ambas es el
IR de [002](002-ir.md).

## ADR-0001 — Motor de PDF: puro Rust sobre `lopdf`

**Decisión**: el motor es `lopdf` (parseo) + el intérprete propio de content
streams (`extract.rs`, `font.rs`, `text.rs`, `span.rs`). Sin C, sin dylibs,
sin binarios externos.

**Motivo**:

- **Autocontención medida**: el binario release sin motor externo pesa 4,1 MB
  y solo enlaza `libSystem` e `libiconv` (verificado con `otool -L`).
- **Cero dependencias externas**: `lopdf`, `image`, `ocrs`/`rten` son puros
  Rust. No hace falta gn/ninja ni una toolchain C++ por plataforma.
- **Licencia**: MIT, sin la carga del AGPL de MuPDF.

**Corrección de un hecho deducido antes afirmado**: `pdfium-render` **no
compila pdfium**. La feature `static` solo enlaza una librería prebuildada
mediante `PDFIUM_STATIC_LIB_PATH`; sin ella, el enlace falla con símbolos
`_FPDF_*` no resueltos (verificado: `cargo build --features static-pdfium`
sin la variable produce `ld: symbol(s) not found`).

**Capacidades que se pierren frente a pdfium/MuPDF**:

- Fidelity en encodings complejos (los bugs `U+FFFD`/`/ToUnicode` ya
  conocidos son de esta clase).
- Rasterizador maduro para páginas escaneadas.

**Rasterizador**: candidato `pdf-render` 2.0.2 (puro Rust: `pdf-interpret`,
`pdfluent-lopdf`, `vello_cpu`, `kurbo`, `rayon`). Pendiente de spike: poca
adopción (5,9 k descargas) y sin verificar que rasterice bien.

**Alternativas descartadas**:

- `pdfium-render` 0.9.7: BSD-3, pero exige construir pdfium (gn/ninja) o
  distribuir una dylib.
- `mupdf` 0.8: compila con `cc` (sin gn/ninja), pero **AGPL**.

## ADR-0002 — OCR: `ocrs` con modelos empaquetados

**Decisión**: `ocrs` 0.14 sobre `rten` 0.28, con los dos modelos ONNX
incrustados en el binario.

**Motivo**: puro Rust (sin C++), sin binarios externos, y los modelos caben
en el binario (ver [004](004-ocr.md)).

**Alternativas descartadas**: `tesseract` (necesita binario o leptonica
estática), `ort` (liga ONNX Runtime de C++).

## ADR-0003 — El IR es el contrato

**Decisión**: todo el pipeline pasa por el IR de [002](002-ir.md). Ninguna
capa consume la salida cruda de otra.

**Motivo**: permite sustituir el motor sin reescribir el Markdown, y permite
serializar el IR a JSON para depurar y para goldens parciales.

## ADR-0004 — `p4l` es el motor activo

**Decisión**: `rust/src/p4l/` (~7k líneas, 184 tests) **es** el motor puro
Rust: `p4l::page::run_page` interpreta el content stream y produce texto con
geometría; `p4l::rag::to_markdown` es el ensamblador.

**Motivo**: al descartar pdfium/MuPDF (ADR-0001), el intérprete propio es la
única vía de extracción. La paridad con `pymupdf4llm` sigue sin ser objetivo
([000](000-vision.md)), pero el código se conserva porque es funcional.

**Consecuencia**: `p4l` se compila en el binario y sus tests son parte de la
suite. `engine.rs` queda como capa de abstracción sobre él.

## Requisitos

- **REQ-ARCH-1**: el binario debe ejecutarse sin Python, sin Docker y sin
  binarios externos (`tesseract`, `pdftotext`).
- **REQ-ARCH-2**: `engine` debe exponer una interfaz `PdfEngine`; el
  implementación concreta debe poder sustituirse sin tocar `ir` ni `md`.
- **REQ-ARCH-3**: cada capa debe poder serializar su entrada/salida a JSON
  para depuración (feature `debug-ir`).
- **REQ-ARCH-4**: el binario debe enlazar sin librerías C externas.

## Validación

- `REQ-ARCH-1`: prueba de integración que ejecuta el binario en un entorno
  sin `tesseract` ni `poppler` y comprueba la salida.
- `REQ-ARCH-2`: prueba que instancia un `PdfEngine` falso y verifica que `md`
  produce la misma salida.
- `REQ-ARCH-4`: `otool -L` (macOS) o `ldd` (Linux) sobre el binario release:
  solo librerías del sistema. Medido: 4,1 MB, `libSystem` e `libiconv`.
