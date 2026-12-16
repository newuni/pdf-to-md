# 007 — Validación

## Niveles

1. **Unitarias**: cada `REQ` de [002](002-ir.md) a [005](005-markdown.md) con
   su prueba.
2. **Goldens**: salidas completas contra `reference/`.
3. **Métricas de calidad**: las de [000](000-vision.md).

## Goldens

- **REQ-VAL-1**: `samples/` debe contener un PDF pequeño por categoría:
  texto, escaneado, tablas, figuras, escaneado + texto.
- **REQ-VAL-2**: cada golden vive en `reference/<stem>.md` y se regenera con
  `tools/golden.sh --update` cuando el cambio de render es intencionado.
- **REQ-VAL-3**: un golden se compara tras normalizar ambas salidas con
  `tools/normalize_baselines.py` (NFKC y afines), para que un cambio de
  normalización no cuente como diferencia.

## Métricas de calidad

- **REQ-VAL-4 — completitud de texto**: para un PDF con layer de texto, la
  relación `caracteres del IR / caracteres del texto extraído por el motor`
  debe ser ≥ 0,99.
- **REQ-VAL-5 — precisión OCR**: sobre un subconjunto rotulado de escaneos, la
  distancia de edición caracteres (CER) debe ser ≤ 10 %. Se mide
  `tools/val5.py`, que reporta **CER y recall** a la vez: el CER sólo divide
  por la longitud del GT, así que penaliza las inserciones y un GT incompleto
  lo infla. El recall (`eq+sub`/GT) separa el ruido del error real.
  - Medido en `samples/scanned-ureta.pdf`: **CER 0,184, recall 94,4 %**.
    Objetivo aún sin alcanzar.
  - El GT debe construirse en **orden visual**, intercalando bloques de texto y
    XObjects por `y`: con el GT sin intercalar, el óptimo de Levenshtein carga
    bloques enteros como inserciones y el CER sube de 0,184 a 0,360 sin que
    cambie el OCR.
- **REQ-VAL-6 — estabilidad**: dos ejecuciones consecutivas sobre el mismo
  PDF deben producir salidas idénticas (hash SHA-256).

## Harness

- `tools/golden.sh`: ejecuta el binario sobre `samples/`, compara contra
  `reference/` y emite `pass=N fail=M`.
- `tools/bench_ocr.rs`: mide [REQ-OCR-10](004-ocr.md).
- `tools/bench_pdf.rs`: mide el throughput de [008](008-performance.md).

## Criterio de cierre de una spec

Una spec se da por cubierta cuando:

1. todos sus `REQ` tienen una prueba en verde que los cita;
2. los goldens de sus categorías pasan;
3. sus métricas están dentro del objetivo.

## Validación de la validación

- **REQ-VAL-7**: `tools/golden.sh` debe fallar cuando un golden cambia
  (prueba negativa, para detectar un harness que siempre pasa).
