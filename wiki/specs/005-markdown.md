# 005 — Markdown para LLM

## Contrato de salida

El Markdown es la **única** salida del binario. Debe ser legible por un humano
y por un LLM sin procesarlo.

### Anclas de página

- **REQ-MD-1**: cada página abre con `<!-- page=N -->` (N empieza en 1).
  Es un comentario HTML: no altera el render y permite al LLM citar la fuente.
- **REQ-MD-2**: las anclas van siempre, incluso en páginas sin texto.

### Bloques de imagen

- **REQ-MD-3**: cada imagen del IR genera un bloque:

```md
![figura p3-2](#img-2)

<!-- ocr-image page=3 index=2 -->
texto OCR aquí
<!-- /ocr-image -->
```

- **REQ-MD-4**: el texto OCR va dentro de un bloque marcado con los comentarios
  de apertura y cierre, para que un LLM sepa qué es texto OCRizado y qué es
  texto nativo.
- **REQ-MD-5**: una imagen sin OCR aplicable (fondo, duplicado, demasiado
  pequeña) genera solo la línea de la imagen, sin bloque OCR.

### Serialización de imágenes

- **REQ-MD-12**: quién serializa el raster lo decide un `ImageSerializer` en el
  borde de la salida (`src/md.rs`), no `ir.rs`. El IR sigue siendo un contrato
  puro de datos sin I/O ([REQ-IR-5](002-ir.md)).
- **REQ-MD-13**: sin `--images-dir`, el destino del enlace es el ancla
  `#img-{id+1}` y no se toca el disco. Es el camino por defecto, así que
  `tools/harness.py` y los tests unitarios no dependen de ficheros externos.
- **REQ-MD-14**: con `--images-dir`, cada `ir::Image` distinto se codifica a PNG
  una sola vez y el enlace es la ruta relativa con `/` como separador, incluso
  en Windows. Un raster que no cuadre con `width × height × canales` cae al
  ancla en vez de fallar la conversión.

### Tablas

- **REQ-MD-6**: las tablas se emiten en GFM con fila de cabecera.
- **REQ-MD-7**: una celda con saltos de línea usa `<br>`; una celda vacía se
  emite vacía, no se rellena.

### Texto

- **REQ-MD-8**: los párrafos se separan por línea en blanco; los saltos de
  línea blandos dentro de un párrafo se conservan.
- **REQ-MD-9**: los encabezados y pies marcados como `repeated`
  ([REQ-EXT-13](003-extraction.md)) no se emiten.
- **REQ-MD-10**: el texto se normaliza a NFKC y se colapsan los espacios
  múltiples; no se traducen ni reescriben palabras.

## Orden

- **REQ-MD-11**: el orden de los bloques en el Markdown es el orden del IR
  (`z`), sin reordenaciones posteriores.

## Validación

- `REQ-MD-1`: prueba golden sobre un PDF de 2 páginas.
- `REQ-MD-4`: prueba que verifica el par de comentarios de un bloque OCR.
- `REQ-MD-9`: prueba sobre un PDF con pie numerado.
- `REQ-MD-11`: prueba que compara el orden de bloques del IR con el orden de
  aparición en el Markdown.
