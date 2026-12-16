# Especificaciones (SDD) — pdf-to-md v2

Índice de las especificaciones que guían la implementación y la validación.
Cada especificación es **normativa**: si el código y una spec discrepan, o el
código cambia y la spec se actualiza, o la spec se marca como obsoleta.

## Índice

| Spec | Contenido | Estado |
| --- | --- | --- |
| [000-vision](000-vision.md) | Problema, objetivo, no-objetivos, métricas de éxito | Activa |
| [001-architecture](001-architecture.md) | Capas, motor de PDF, ADRs | Activa |
| [002-ir](002-ir.md) | Contrato interno `Document`/`Page`/`Block`/`Image` | Activa |
| [003-extraction](003-extraction.md) | Requisitos de extracción (texto, imágenes, escaneado) | Activa |
| [004-ocr](004-ocr.md) | Motor OCR, modelos empaquetados, políticas | Activa |
| [005-markdown](005-markdown.md) | Formato de salida pensado para LLMes | Activa |
| [006-cli](006-cli.md) | Superficie de comandos y flags | Activa |
| [007-validation](007-validation.md) | Goldens, métricas de calidad, harness | Activa |
| [008-performance](008-performance.md) | Presupuestos de tiempo y tamaño | Activa |

## Convenciones

- **Identificadores**: cada requisito lleva un id `REQ-<spec>-<n>`
  (p. ej. `REQ-OCR-3`). Las pruebas citan el id que cubren en su nombre o en
  un comentario, de modo que la trazabilidad sea buscable.
- **Modalidad**: `debe` = obligatorio; `debería` = deseable; `puede` = opcional.
- **Estado de una spec**: `Activa`, `Parcial` (hay requisitos sin cubrir),
  `Obsoleta`. El estado se refleja también en `wiki/status.md`.
- **Cobertura**: una spec se considera cubierta cuando todos sus `REQ` tienen
  al menos una prueba en verde que los cita. Sin prueba, un requisito es
  `Parcial` aunque el código exista.

## Ciclo de trabajo

1. Leer la spec afectada y su `REQ` pendiente.
2. Escribir la prueba que falla por la causa esperada.
3. Implementar el cambio mínimo.
4. Ejecutar la prueba y las de regresión.
5. Apuntar el resultado real y la evidencia en `wiki/status.md`.

## Relación con `wiki/status.md`

`wiki/status.md` registra **qué se hizo y con qué evidencia**; estas specs
registran **qué se debe cumplir**. Ninguna tarea se cierra sin su entrada en
`wiki/status.md`.
