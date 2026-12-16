# 000 — Visión

## Problema

Los PDFs son el formato de entrada habitual de los documentos internos, pero
son hostiles para un LLM: el texto viene sin orden de lectura fiable, las
tablas son geometría, las figuras son píxeles y los escaneos son imágenes sin
texto. Un LLM frontera recibe un PDF y tiene que adivinar; recibe Markdown
con anclas estables y el texto de las figuras OCRizado y tiene que leer.

## Objetivo

Un **binario único** `pdf-to-md` que convierte un PDF en Markdown apto para
consumo por un LLM, con estas propiedades:

1. **Autocontenido**: sin Python, sin servicios de red, sin Docker, sin
   binarios externos. Modelos OCR empaquetados dentro del binario.
2. **Rápido**: dentro del presupuesto de [008](008-performance.md).
3. **Determinista**: la misma entrada produce la misma salida, salvo el OCR
   (que es determinista por versión de modelo).
4. **Portable**: un único archivo ejecutable por plataforma, sin instalador.

## No-objetivos

- **Paridad byte-a-byte con `pymupdf4llm`**. La ruta Python queda como
  referencia histórica; el producto no se mide contra ella.
- **VLM local** para describir figuras. Se especifica en una fase posterior.
- **OCR de manuscritos** ni de idiomas no latinos.
- **GUI**, servidor HTTP ni librería pública. El producto es la CLI.
- **Reescribir el parser PDF**. Se delega en una librería (ver
  [ADR-0001](001-architecture.md)).

## Métricas de éxito

| Métrica | Objetivo | Cómo se mide |
| --- | --- | --- |
| PDFs convertidos sin intervención | 100 % de `samples/` | [007](007-validation.md) |
| Texto del layer de texto recuperado | ≥ 99 % de los caracteres | [007](007-validation.md) |
| Precisión OCR en escaneos de referencia | ≥ 90 % caracteres | [007](007-validation.md) |
| Throughput en PDFs de texto | ≥ 5 páginas/s | [008](008-performance.md) |
| Tamaño del binario | ≤ 25 MB | [008](008-performance.md) |

## Estado actual (contrastado, no deducido)

- Crate (en la raíz): tests en verde, binario de 21,5 MB, sin Python en tiempo de
  ejecución.
- La ruta Python (`pdf_to_md/`, Docker) se ha retirado: el binario Rust es el
  producto y `tools/harness.py` conserva los goldens como oráculo histórico.
- El motor OCR empaquetado (`ocrs`) y la salida Markdown orientada a LLM están
  construidos.
