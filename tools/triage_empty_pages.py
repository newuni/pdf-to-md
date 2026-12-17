#!/usr/bin/env python3
"""Triaje de avisos empty_page de audit_batch.py, inspeccionando el PDF."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zlib
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

PAGE_NUM_RE = re.compile(r"P[áa]gina\s+(\d+)", re.IGNORECASE)
OBJ_RE = re.compile(rb"(?:^|[\r\n])\s*(\d+)\s+(\d+)\s+obj\b(.*?)\bendobj\b", re.DOTALL)
REF_RE = re.compile(rb"(\d+)\s+\d+\s+R\b")
FILTER_RE = re.compile(rb"/Filter\s*(?:\[([^\]]*)\]|/([A-Za-z0-9]+))")
DECODE_NAME_RE = re.compile(rb"/([A-Za-z0-9]+Decode)\b")
XOBJ_ENTRY_RE = re.compile(rb"/([^\s/<>\[\]()]+)\s+(\d+)\s+\d+\s+R\b")
DO_OP_RE = re.compile(rb"/([^\s/<>\[\]()]+)\s+Do\b")
BT_BLOCK_RE = re.compile(rb"\bBT\b.*?\bET\b", re.DOTALL)
TEXT_OP_RE = re.compile(
    rb"(?:\((?:\\.|[^\\()])*\S(?:\\.|[^\\()])*\)|<[0-9A-Fa-f]{2,}>)\s*(?:Tj|'|\")"
    rb"|\[[^\]]*(?:\((?:\\.|[^\\()])*\S(?:\\.|[^\\()])*\)|<[0-9A-Fa-f]{2,}>)[^\]]*\]\s*TJ",
    re.DOTALL,
)
LIT_STR_RE = re.compile(rb"\((?:\\.|[^\\()])*\)")
PATH_DRAW_RE = re.compile(rb"(?:^|[\s\])])(?:S|s|f\*?|B\*?|b\*?)(?=\s|$)")
PATH_BUILD_RE = re.compile(rb"(?:^|[\s\])])(?:m|l|c|re)(?=\s|$)")
ROOT_TRAILER_RE = re.compile(rb"/Root\s+(\d+)\s+\d+\s+R\b")


@dataclass
class PageReport:
    md_file: str
    pdf_file: str
    page: int
    bucket: str
    backend: str
    images: int
    image_filters: list[str]
    form_xobjects: int
    text_ops: int
    vector_ops: int
    note: str = ""


def classify(
    images: int,
    image_filters: list[str],
    form_xobjects: int,
    text_ops: int,
    vector_ops: int,
    note: str = "",
) -> str:
    if any("JBIG2" in f.upper() for f in image_filters):
        return "jbig2_image"
    if "no_pdf" in note or "parse_error" in note:
        return "error"
    if "objstm_unresolved" in note:
        return "unknown_compressed"
    if text_ops > 0:
        return "hidden_text_layer"
    if form_xobjects > 0 and images == 0:
        return "form_xobject"
    if images > 0:
        return "image_without_text"
    if vector_ops >= 3:
        return "vector_drawings"
    return "true_blank"


def inspect_with_fitz(pdf_path: Path, page_num: int) -> tuple[PageReport | None, str]:
    try:
        import fitz  # type: ignore
    except ImportError:
        return None, "missing"

    doc = fitz.open(pdf_path)
    try:
        if page_num < 1 or page_num > len(doc):
            return None, f"page_out_of_range({len(doc)})"
        page = doc[page_num - 1]
        imgs = page.get_images(full=True)
        filters: set[str] = set()
        for info in imgs:
            xref = info[0]
            try:
                obj_str = doc.xref_object(xref).encode("latin1", errors="ignore")
                fm = FILTER_RE.search(obj_str)
                if fm:
                    raw = fm.group(1) if fm.group(1) is not None else f"/{fm.group(2).decode()}".encode()
                    for dm in DECODE_NAME_RE.finditer(raw):
                        filters.add(dm.group(1).decode("ascii", errors="ignore"))
            except Exception:
                pass

        try:
            form_count = len(page.get_xobjects())
        except Exception:
            form_count = 0

        text_len = len(page.get_text("text").strip())
        drawings = len(page.get_drawings())
        sorted_filters = sorted(filters)
        bucket = classify(len(imgs), sorted_filters, form_count, text_len, drawings)
        return (
            PageReport(
                md_file="",
                pdf_file=str(pdf_path),
                page=page_num,
                bucket=bucket,
                backend="fitz",
                images=len(imgs),
                image_filters=sorted_filters,
                form_xobjects=form_count,
                text_ops=text_len,
                vector_ops=drawings,
            ),
            "ok",
        )
    finally:
        doc.close()


def extract_balanced_dict(data: bytes, key_pattern: bytes) -> bytes | None:
    m = re.search(key_pattern + rb"\s*<<", data)
    if not m:
        return None
    i = m.end() - 2
    start = i
    depth = 0
    paren = 0
    n = len(data)
    while i < n:
        ch = data[i]
        if ch == 0x5C and paren > 0:  # escape dentro de literal (...)
            i += 2
            continue
        if ch == 0x28:  # (
            paren += 1
            i += 1
            continue
        if ch == 0x29 and paren > 0:  # )
            paren -= 1
            i += 1
            continue
        if paren == 0:
            two = data[i : i + 2]
            if two == b"<<":
                depth += 1
                i += 2
                continue
            if two == b">>":
                depth -= 1
                i += 2
                if depth == 0:
                    return data[start:i]
                continue
        i += 1
    return None


def split_obj(body: bytes) -> tuple[bytes, bytes | None]:
    sm = re.search(rb"stream(?:\r\n|\n|\r)", body)
    if not sm:
        return body, None
    header = body[: sm.start()]
    rest = body[sm.end() :]
    em = re.search(rb"endstream\b", rest)
    raw_stream = rest[: em.start()] if em else rest
    return header, raw_stream.rstrip(b"\r\n")


def decode_stream(header: bytes, raw_stream: bytes | None) -> bytes:
    if raw_stream is None:
        return b""
    fm = FILTER_RE.search(header)
    if not fm:
        return raw_stream
    filt_bytes = fm.group(1) if fm.group(1) is not None else fm.group(2)
    if b"FlateDecode" in filt_bytes and not any(
        other in filt_bytes for other in (b"ASCII85", b"ASCIIHex", b"LZW", b"RunLength")
    ):
        for wbits in (15, -15):
            try:
                return zlib.decompress(raw_stream, wbits)
            except zlib.error:
                continue
        return b""
    return b""


def get_filter_names(header: bytes) -> set[str]:
    names: set[str] = set()
    fm = FILTER_RE.search(header)
    if not fm:
        return names
    if fm.group(2) is not None:
        names.add(fm.group(2).decode("ascii", errors="ignore"))
    elif fm.group(1) is not None:
        for dm in DECODE_NAME_RE.finditer(fm.group(1)):
            names.add(dm.group(1).decode("ascii", errors="ignore"))
    return names


def resolve_dict(objs: dict[int, bytes], parent: bytes, key: bytes) -> bytes | None:
    inline = extract_balanced_dict(parent, key)
    if inline is not None:
        return inline
    rm = re.search(key + rb"\s+(\d+)\s+\d+\s+R\b", parent)
    if rm:
        target = objs.get(int(rm.group(1)))
        if target is not None:
            hdr, _ = split_obj(target)
            return hdr
    return None


def parse_xobject_map(objs: dict[int, bytes], resources: bytes | None) -> dict[bytes, int]:
    if not resources:
        return {}
    xdict = resolve_dict(objs, resources, rb"/XObject")
    if not xdict:
        return {}
    return {m.group(1): int(m.group(2)) for m in XOBJ_ENTRY_RE.finditer(xdict)}


def scan_content_stream(
    objs: dict[int, bytes],
    stream_bytes: bytes,
    resources: bytes | None,
    visited_forms: set[int],
    acc: dict,
) -> None:
    # 1. Operadores de texto dentro de bloques BT..ET
    for bt in BT_BLOCK_RE.finditer(stream_bytes):
        if TEXT_OP_RE.search(bt.group(0)):
            acc["text_ops"] += 1

    # 2. Trazos vectoriales fuera de bloques de texto y literales
    no_text = BT_BLOCK_RE.sub(b" ", stream_bytes)
    no_text = LIT_STR_RE.sub(b" ", no_text)
    if PATH_BUILD_RE.search(no_text):
        acc["vector_ops"] += len(PATH_DRAW_RE.findall(no_text))

    # 3. XObjects realmente invocados mediante `/Nombre Do`
    xmap = parse_xobject_map(objs, resources)
    for dm in DO_OP_RE.finditer(no_text):
        ref_id = xmap.get(dm.group(1))
        if ref_id is None or ref_id not in objs:
            continue
        hdr, raw = split_obj(objs[ref_id])
        if re.search(rb"/Subtype\s*/Image\b", hdr):
            acc["images"] += 1
            acc["filters"].update(get_filter_names(hdr))
        elif re.search(rb"/Subtype\s*/Form\b", hdr):
            if ref_id in visited_forms:
                continue
            visited_forms.add(ref_id)
            acc["forms"] += 1
            nested_res = resolve_dict(objs, hdr, rb"/Resources") or resources
            nested_stream = decode_stream(hdr, raw)
            if nested_stream:
                scan_content_stream(objs, nested_stream, nested_res, visited_forms, acc)


def walk_pages(
    objs: dict[int, bytes],
    node_id: int,
    inherited_res: bytes | None,
    pages: list[tuple[int, bytes, bytes | None]],
    visited: set[int],
) -> None:
    if node_id in visited or node_id not in objs:
        return
    visited.add(node_id)
    hdr, _ = split_obj(objs[node_id])
    own_res = resolve_dict(objs, hdr, rb"/Resources")
    cur_res = own_res if own_res is not None else inherited_res

    kids_m = re.search(rb"/Kids\s*(?:\[([^\]]*)\]|(\d+)\s+\d+\s+R\b)", hdr)
    if kids_m or re.search(rb"/Type\s*/Pages\b", hdr):
        kids_raw = b""
        if kids_m:
            if kids_m.group(1) is not None:
                kids_raw = kids_m.group(1)
            else:
                kobj = objs.get(int(kids_m.group(2)), b"")
                am = re.search(rb"\[([^\]]*)\]", kobj)
                if am:
                    kids_raw = am.group(1)
        for rm in REF_RE.finditer(kids_raw):
            walk_pages(objs, int(rm.group(1)), cur_res, pages, visited)
    elif re.search(rb"/Type\s*/Page\b", hdr):
        pages.append((node_id, hdr, cur_res))


def get_page_contents(objs: dict[int, bytes], page_hdr: bytes) -> list[bytes]:
    cm = re.search(rb"/Contents\s*(?:\[([^\]]*)\]|(\d+)\s+\d+\s+R\b)", page_hdr)
    if not cm:
        return []
    refs: list[int] = []
    if cm.group(1) is not None:
        refs = [int(m.group(1)) for m in REF_RE.finditer(cm.group(1))]
    else:
        cid = int(cm.group(2))
        body = objs.get(cid, b"")
        hdr, raw = split_obj(body)
        if raw is None and body.lstrip().startswith(b"["):
            refs = [int(m.group(1)) for m in REF_RE.finditer(body)]
        else:
            decoded = decode_stream(hdr, raw)
            return [decoded] if decoded else []

    out: list[bytes] = []
    for rid in refs:
        if rid in objs:
            hdr, raw = split_obj(objs[rid])
            decoded = decode_stream(hdr, raw)
            if decoded:
                out.append(decoded)
    return out


def load_pdf_bytes_maybe_qpdf(pdf_path: Path) -> tuple[bytes, str]:
    qpdf = shutil.which("qpdf")
    if qpdf:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            proc = subprocess.run(
                [qpdf, "--qdf", "--object-streams=disable", str(pdf_path), str(tmp_path)],
                capture_output=True,
                check=False,
            )
            if proc.returncode in (0, 3) and tmp_path.stat().st_size > 0:
                return tmp_path.read_bytes(), "qpdf+stdlib"
        finally:
            tmp_path.unlink(missing_ok=True)
    return pdf_path.read_bytes(), "stdlib"


def inspect_with_stdlib(
    cache: dict[Path, tuple[bytes, str, dict[int, bytes], list[tuple[int, bytes, bytes | None]]]],
    pdf_path: Path,
    page_num: int,
) -> PageReport:
    if pdf_path not in cache:
        data, backend = load_pdf_bytes_maybe_qpdf(pdf_path)
        # Sobrescribe IDs repetidos para respetar actualizaciones incrementales (firmas)
        objs: dict[int, bytes] = {int(m.group(1)): m.group(3) for m in OBJ_RE.finditer(data)}
        roots = ROOT_TRAILER_RE.findall(data)
        root_id = int(roots[-1]) if roots else None
        if root_id is None:
            for oid, body in objs.items():
                if re.search(rb"/Type\s*/Catalog\b", split_obj(body)[0]):
                    root_id = oid
                    break

        pages: list[tuple[int, bytes, bytes | None]] = []
        if root_id is not None and root_id in objs:
            root_hdr, _ = split_obj(objs[root_id])
            pm = re.search(rb"/Pages\s+(\d+)\s+\d+\s+R\b", root_hdr)
            if pm:
                walk_pages(objs, int(pm.group(1)), None, pages, set())
        cache[pdf_path] = (data, backend, objs, pages)

    data, backend, objs, pages = cache[pdf_path]
    if page_num < 1 or page_num > len(pages):
        has_objstm = b"/ObjStm" in data
        note = "objstm_unresolved" if has_objstm else f"parse_error(pages={len(pages)})"
        doc_filters = sorted(
            {m.group(1).decode("ascii", errors="ignore") for m in DECODE_NAME_RE.finditer(data)}
        )
        jbig_doc = [f for f in doc_filters if "JBIG2" in f.upper()]
        return PageReport(
            md_file="",
            pdf_file=str(pdf_path),
            page=page_num,
            bucket=classify(0, jbig_doc, 0, 0, 0, note),
            backend=backend,
            images=0,
            image_filters=jbig_doc,
            form_xobjects=0,
            text_ops=0,
            vector_ops=0,
            note=note + (" (instala qpdf o PyMuPDF para triaje exacto)" if has_objstm else ""),
        )

    _, page_hdr, page_res = pages[page_num - 1]
    streams = get_page_contents(objs, page_hdr)
    acc: dict = {"images": 0, "filters": set(), "forms": 0, "text_ops": 0, "vector_ops": 0}
    visited_forms: set[int] = set()
    for st in streams:
        scan_content_stream(objs, st, page_res, visited_forms, acc)

    sorted_filters = sorted(acc["filters"])
    note = ""
    if b"/Encrypt" in data:
        note = "pdf_has_encrypt_dict"
    return PageReport(
        md_file="",
        pdf_file=str(pdf_path),
        page=page_num,
        bucket=classify(acc["images"], sorted_filters, acc["forms"], acc["text_ops"], acc["vector_ops"], note),
        backend=backend,
        images=acc["images"],
        image_filters=sorted_filters,
        form_xobjects=acc["forms"],
        text_ops=acc["text_ops"],
        vector_ops=acc["vector_ops"],
        note=note,
    )


def map_md_to_pdf(md_rel: str, input_dir: Path) -> Path | None:
    rel_path = Path(md_rel)
    direct = (input_dir / rel_path.with_suffix(".pdf")).resolve()
    if direct.is_file():
        return direct
    matches = sorted(input_dir.rglob(f"{rel_path.stem}.pdf"))
    return matches[0] if matches else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Triaje de avisos empty_page de audit_batch.py.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directorio con los PDFs originales.")
    parser.add_argument("--audit-json", type=Path, default=None, help="JSON guardado de audit_batch.py --json.")
    parser.add_argument("--md-dir", type=Path, default=None, help="Si no pasas --audit-json, ejecuta audit_batch.py sobre este directorio.")
    parser.add_argument("--audit-script", type=Path, default=Path("tools/audit_batch.py"))
    parser.add_argument("--json", action="store_true", help="Emite el informe en JSON.")
    args = parser.parse_args()

    if args.audit_json is not None:
        audit_data = json.loads(args.audit_json.read_text(encoding="utf-8"))
    elif args.md_dir is not None:
        proc = subprocess.run(
            [sys.executable, str(args.audit_script), str(args.md_dir), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        if not proc.stdout.strip():
            print(proc.stderr or "audit_batch.py no produjo salida JSON.", file=sys.stderr)
            return 2
        audit_data = json.loads(proc.stdout)
    else:
        parser.error("Debes pasar --audit-json o --md-dir.")

    empty_findings = [f for f in audit_data.get("findings", []) if f.get("kind") == "empty_page"]
    if not empty_findings:
        print("No hay avisos empty_page que clasificar.")
        return 0

    stdlib_cache: dict = {}
    reports: list[PageReport] = []

    for f in empty_findings:
        md_rel = str(f.get("file", ""))
        pm = PAGE_NUM_RE.search(str(f.get("detail", "")))
        page_num = int(pm.group(1)) if pm else 0
        pdf_path = map_md_to_pdf(md_rel, args.input_dir)
        if pdf_path is None or page_num == 0:
            reports.append(
                PageReport(
                    md_file=md_rel,
                    pdf_file="?",
                    page=page_num,
                    bucket="error",
                    backend="none",
                    images=0,
                    image_filters=[],
                    form_xobjects=0,
                    text_ops=0,
                    vector_ops=0,
                    note="no_pdf_match",
                )
            )
            continue

        rep, status = inspect_with_fitz(pdf_path, page_num)
        if rep is None:
            if status != "missing":
                rep = PageReport(
                    md_file=md_rel,
                    pdf_file=str(pdf_path),
                    page=page_num,
                    bucket="error",
                    backend="fitz",
                    images=0,
                    image_filters=[],
                    form_xobjects=0,
                    text_ops=0,
                    vector_ops=0,
                    note=f"parse_error:{status}",
                )
            else:
                rep = inspect_with_stdlib(stdlib_cache, pdf_path, page_num)
        rep.md_file = md_rel
        reports.append(rep)

    counts = Counter(r.bucket for r in reports)
    if args.json:
        print(
            json.dumps(
                {
                    "total_empty_pages": len(reports),
                    "by_bucket": dict(sorted(counts.items())),
                    "pages": [asdict(r) for r in reports],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    print(f"Triaje de {len(reports)} avisos empty_page:")
    for bucket, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"  - {bucket:22s}: {count}")
    print("\nDetalle:")
    for r in reports:
        flt = ",".join(r.image_filters) if r.image_filters else "-"
        note = f" [{r.note}]" if r.note else ""
        print(
            f"[{r.bucket:18s}] {r.md_file} p.{r.page:<3} "
            f"(img={r.images} filt={flt} form={r.form_xobjects} "
            f"txt={r.text_ops} vec={r.vector_ops} via={r.backend}){note}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())