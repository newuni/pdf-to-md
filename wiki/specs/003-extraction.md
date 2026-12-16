# 003 — Extracción

## Requisitos

### Texto

- **REQ-EXT-1**: cada carácter debe llevar su `bbox` en puntos de página y su
  `font`. Sin `bbox` no hay orden de lectura posible.
- **REQ-EXT-2**: el texto debe salir con los caracteres correctos para
  fuentes Type0 (CID), TrueType y Type 1, incluida la ausencia de `/ToUnicode`
  (en ese caso el carácter se emite con el código de la fuente, no con un
  `U+FFFD`).
- **REQ-EXT-3**: `/ActualText` y los spans con `ActualText` deben respetarse;
  son la fuente de los caracteres invisibles (p. ej. `U+200B` tras una viñeta).
- **REQ-EXT-4**: los caracteres tachados (`strikeout`) y subrayados deben
  marcarse con un flag, no descartarse.

### Detección de escaneado

- **REQ-EXT-5**: una página se considera escaneada cuando su layer de texto
  aporta menos de `--text-threshold` caracteres alfanuméricos en las primeras
  `--text-sample-pages` páginas. El umbral por defecto es 30.
- **REQ-EXT-6**: en una página escaneada el OCR se aplica al **raster de la
  página completa**, no a las imágenes incrustadas.

### Imágenes

- **REQ-EXT-7**: toda imagen incrustada debe extraerse con su `bbox` en la
  página y su raster original (sin reescalar).
- **REQ-EXT-8**: una imagen cuyo área cubre ≥ 90 % del clip de la página es
  fondo de página, no figura, y se descarta del IR.
- **REQ-EXT-9**: las imágenes repetidas en varias páginas (logos, pies) deben
  deduplizarse por hash de píxeles; la copia se marca como `duplicate` y no
  genera bloque de OCR.

### Tablas

- **Límite conocido**: `JBIG2Decode` no se implementa. `raw_image` devuelve
  `unsupported filter: JBIG2Decode` en vez de fallar en silencio; exige
  tablas `JBIG2Globals` externas y no aparece en `input/`.
- **REQ-EXT-10**: las tablas deben detectarse a partir de los `drawings`
  (líneas y rectángulos) y asociarse a las celdas porcontainment.
- **REQ-EXT-11**: una tabla de una columna o sin texto se descarta.

### Orden de lectura

- **REQ-EXT-12**: los bloques deben ordenarse por `doctop` y, a igualdad, por
  `x0`. Cuando la página tenga varias columnas, los bloques de una columna se
  agrupan antes de pasar a la siguiente.
- **REQ-EXT-13**: encabezados y pies repetidos en más del 60 % de las páginas
  deben marcarse como `repeated` y no emitirse en el Markdown.

## Validación

- `REQ-EXT-2`: prueba unitaria sobre una fuente CID sin `/ToUnicode`.
- `REQ-EXT-5`: prueba sobre un PDF escaneado de 3 páginas.
- `REQ-EXT-8`: prueba con una imagen de fondo a página completa.
- `REQ-EXT-9`: prueba con un logo repetido en 5 páginas.
- `REQ-EXT-13`: prueba sobre un PDF con pie de página numerado.
