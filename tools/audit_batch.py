#!/usr/bin/env python3
"""Audita salidas Markdown de `pdf-to-md batch` en busca de degradaciones reales."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

FENCE_RE = re.compile(r"^(`{3,}|~{3,})")
# `md.rs` emite `<!-- page=N -->`; la forma con `=` y la sin ella son ambas
# válidas, y el IR también puede dejar una ancla `<a id="page-N">`.
PAGE_ANCHOR_RE = re.compile(
    r'(?:<a\s+(?:id|name)=["\']page-?(\d+)["\'][^>]*>(?:</a>)?'
    r'|<!--\s*page\s*=?\s*(\d+)\s*-->)',
    re.IGNORECASE,
)
IMG_LINK_RE = re.compile(r'!\[([^\]]*)\]\((<[^>]+>|[^)\s]+)(?:\s+"[^"]*")?\)')
TABLE_SEP_RE = re.compile(r"^\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?$")
STDERR_ALERT_RE = re.compile(
    r"(jbig2|encrypt|password|corrupt|panic|error|warn|failed|unsupported)",
    re.IGNORECASE,
)


@dataclass
class Finding:
    severity: str  # "error" | "warn"
    kind: str      # broken_image | empty_doc | empty_page | broken_table | encoding | stderr
    file: str
    detail: str


def strip_fenced_blocks(text: str) -> str:
    """Reemplaza bloques con vallas por líneas vacías para evitar falsos positivos."""
    out: list[str] = []
    fence: str | None = None
    for line in text.splitlines():
        m = FENCE_RE.match(line.lstrip())
        if m:
            marker = m.group(1)
            if fence is None:
                fence = marker[0] * len(marker)
            elif line.lstrip().startswith(fence):
                fence = None
            out.append("")
            continue
        out.append("" if fence is not None else line)
    return "\n".join(out)


def count_table_cols(line: str) -> int:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    # Cuenta separadores `|` no escapados
    return len(re.findall(r"(?<!\\)\|", s)) + 1


def audit_markdown(
    md_path: Path,
    root: Path,
    min_doc_chars: int,
    min_page_chars: int,
    forbid_hash_anchors: bool,
) -> list[Finding]:
    findings: list[Finding] = []
    rel = str(md_path.relative_to(root))
    raw = md_path.read_text(encoding="utf-8", errors="replace")

    if "\ufffd" in raw:
        findings.append(
            Finding(
                "warn",
                "encoding",
                rel,
                f"Contiene {raw.count(chr(0xFFFD))} caracteres de reemplazo (U+FFFD).",
            )
        )

    clean = strip_fenced_blocks(raw)
    visible_chars = len(re.sub(r"\s+", "", clean))
    if visible_chars < min_doc_chars:
        findings.append(
            Finding(
                "error",
                "empty_doc",
                rel,
                f"Documento casi vacío ({visible_chars} caracteres visibles < {min_doc_chars}).",
            )
        )

    # 1. Enlaces de imagen rotos o anclas #img-* sin extraer
    for match in IMG_LINK_RE.finditer(clean):
        target = match.group(2).strip("<>")
        if target.startswith(("http://", "https://", "data:")):
            continue
        if target.startswith("#"):
            if forbid_hash_anchors and target.startswith("#img-"):
                findings.append(
                    Finding(
                        "warn",
                        "broken_image",
                        rel,
                        f"Ancla sin serializar en disco: {target}",
                    )
                )
            continue
        resolved = (md_path.parent / target).resolve()
        if not resolved.is_file():
            findings.append(
                Finding(
                    "error",
                    "broken_image",
                    rel,
                    f"Imagen inexistente: {target}",
                )
            )

    # 2. Páginas vacías inesperadas entre anclas de página.
    # `md.rs:219` emite la ancla AL FINAL de los bloques de su página, así que el
    # troco que pertenece a la página N va desde la ancla anterior hasta ésta.
    anchors = list(PAGE_ANCHOR_RE.finditer(clean))
    if len(anchors) >= 2:
        for idx, anchor in enumerate(anchors):
            page_num = anchor.group(1) or anchor.group(2) or "?"
            start = anchors[idx - 1].end() if idx else 0
            end = anchor.start()
            chunk = clean[start:end]
            has_img = bool(IMG_LINK_RE.search(chunk))
            chunk_chars = len(re.sub(r"\s+", "", chunk))
            if chunk_chars < min_page_chars and not has_img:
                findings.append(
                    Finding(
                        "warn",
                        "empty_page",
                        rel,
                        f"Página {page_num} prácticamente vacía ({chunk_chars} chars, sin imagen).",
                    )
                )

    # 3. Tablas GFM malformadas o con columnas desalineadas
    lines = clean.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|") and "|" in lines[i].lstrip()[1:]:
            block_start = i
            block: list[str] = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                block.append(lines[i])
                i += 1
            if len(block) >= 2:
                if not TABLE_SEP_RE.match(block[1].strip()):
                    findings.append(
                        Finding(
                            "warn",
                            "broken_table",
                            rel,
                            f"Bloque tipo tabla sin separador GFM válido en línea {block_start + 1}.",
                        )
                    )
                else:
                    expected_cols = count_table_cols(block[0])
                    for offset, row in enumerate(block):
                        cols = count_table_cols(row)
                        if cols != expected_cols:
                            findings.append(
                                Finding(
                                    "warn",
                                    "broken_table",
                                    rel,
                                    f"Tabla en línea {block_start + 1}: fila {offset + 1} tiene {cols} columnas (esperadas {expected_cols}).",
                                )
                            )
                            break
        else:
            i += 1

    return findings


def parse_stderr_lines(stderr_text: str) -> list[Finding]:
    findings: list[Finding] = []
    for line in stderr_text.splitlines():
        s = line.strip()
        if s and STDERR_ALERT_RE.search(s):
            sev = "error" if re.search(r"(error|panic|failed)", s, re.I) else "warn"
            findings.append(Finding(sev, "stderr", "<batch-stderr>", s))
    return findings


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audita salidas Markdown de pdf-to-md batch."
    )
    parser.add_argument(
        "out_dir",
        type=Path,
        help="Directorio con los .md generados (o destino si se usa --input-dir).",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Si se indica, ejecuta `pdf-to-md batch` antes de auditar y captura stderr.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Directorio de imágenes a pasar a `pdf-to-md batch` (activa comprobación de anclas #img-*).",
    )
    parser.add_argument(
        "--bin",
        default="pdf-to-md",
        help="Ruta al binario pdf-to-md (por defecto: pdf-to-md en PATH).",
    )
    parser.add_argument(
        "--min-doc-chars",
        type=int,
        default=40,
        help="Umbral mínimo de caracteres visibles por documento (default: 40).",
    )
    parser.add_argument(
        "--min-page-chars",
        type=int,
        default=15,
        help="Umbral mínimo de caracteres visibles por página entre anclas (default: 15).",
    )
    parser.add_argument(
        "--stderr-log",
        type=Path,
        default=None,
        help="Fichero opcional con el stderr guardado de una ejecución previa.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emite el informe en JSON.",
    )
    args = parser.parse_args()

    findings: list[Finding] = []

    if args.input_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [args.bin, "batch", str(args.input_dir), "--output-dir", str(args.out_dir)]
        if args.images_dir is not None:
            cmd.extend(["--images-dir", str(args.images_dir)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            findings.append(
                Finding(
                    "error",
                    "stderr",
                    "<batch-exit>",
                    f"`pdf-to-md batch` terminó con código {proc.returncode}.",
                )
            )
        findings.extend(parse_stderr_lines(proc.stderr))

    if args.stderr_log is not None and args.stderr_log.is_file():
        findings.extend(
            parse_stderr_lines(args.stderr_log.read_text(encoding="utf-8", errors="replace"))
        )

    md_files = sorted(args.out_dir.rglob("*.md"))
    if not md_files:
        print(f"No se encontraron ficheros .md en {args.out_dir}", file=sys.stderr)
        return 2

    for md in md_files:
        findings.extend(
            audit_markdown(
                md,
                args.out_dir,
                min_doc_chars=args.min_doc_chars,
                min_page_chars=args.min_page_chars,
                forbid_hash_anchors=args.images_dir is not None,
            )
        )

    errors = [f for f in findings if f.severity == "error"]
    warns = [f for f in findings if f.severity == "warn"]

    if args.json:
        print(
            json.dumps(
                {
                    "files_audited": len(md_files),
                    "errors": len(errors),
                    "warnings": len(warns),
                    "findings": [asdict(f) for f in findings],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(
            f"Auditados {len(md_files)} .md -> {len(errors)} errores, {len(warns)} avisos"
        )
        for f in findings:
            print(f"[{f.severity.upper():5}] ({f.kind}) {f.file}: {f.detail}")

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())