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
  `tools/harness.py --oracle --update` cuando el cambio de render es
  intencionado.
- **REQ-VAL-3**: un golden se compara tras normalizar ambas salidas (NFKC y
  colapso de espacios, en `normalize()` de `tools/harness.py`), para que un
  cambio de normalización no cuente como diferencia.

## Métricas de calidad

- **REQ-VAL-4 — completitud de texto**: para un PDF con layer de texto, la
  relación `caracteres del IR / caracteres del texto extraído por el motor`
  debe ser ≥ 0,99.
- **REQ-VAL-5 — precisión OCR**: sobre un subconjunto rotulado de escaneos, la
  distancia de edición caracteres (CER) debe ser ≤ 10 %. Se mide
  `tools/val5.py`, que reporta **CER y recall** a la vez: el CER sólo divide
  por la longitud del GT, así que penaliza las inserciones y un GT incompleto
  lo infla. El recall (`eq+sub`/GT) separa el ruido del error real.
  - Medido en `samples/scanned-ureta.pdf`: **CER 0,190, recall 94,5 %**.
    Objetivo aún sin alcanzar.
  - **Guarda de no-regresión en v0.1**: `recall ≥ 0,90` y `CER ≤ 0,20`. El
    objetivo `CER ≤ 0,10` queda en el backlog de v0.2, cuando exista un modelo
    compacto con alfabeto latino completo o un backend VLM opcional.
  - El GT debe construirse en **orden visual**, intercalando bloques de texto y
    XObjects por `y`: con el GT sin intercalar, el óptimo de Levenshtein carga
    bloques enteros como inserciones y el CER sube de 0,184 a 0,360 sin que
    cambie el OCR.
- **REQ-VAL-6 — estabilidad**: dos ejecuciones consecutivas sobre el mismo
  PDF deben producir salidas idénticas (hash SHA-256).

## Harness

- `tools/harness.py`: ejecuta el binario sobre `samples/`, compara contra
  `reference/` y emite `pass=N fail=M`. Sin `--oracle` no necesita
  `pymupdf4llm`, así que corre en CI tras el corte de Python.
- `tools/val5.py`: mide [REQ-VAL-5](#metricas-de-calidad) contra la capa de
  texto del escaneo original.

## Criterio de cierre de una spec

Una spec se da por cubierta cuando cada uno de sus `REQ` se satisface por al
menos una de estas tres vías:

1. **prueba automatizada** en verde (`cargo test` o `tools/harness.py`);
2. **verificación de artefacto o de CI** (tamaño del binario, ausencia de
   binarios externos, benchmarks de [008](008-performance.md));
3. **diferido explícitamente a `v0.2`**, anotado en `wiki/status.md`.

Un comentario `REQ-*` en el código **no** cuenta como prueba: cita el requisito
pero no lo verifica.

## Validación de la validación

- **REQ-VAL-7**: `tools/harness.py` debe fallar cuando un golden cambia
  (prueba negativa, para detectar un harness que siempre pasa).
