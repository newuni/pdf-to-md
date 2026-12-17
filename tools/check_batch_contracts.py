#!/usr/bin/env python3
"""Comprueba contratos reales de `pdf-to-md batch`: --skip-existing, --workers y fallo parcial."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SENTINEL = "\n<!-- sentinel-skip-existing-check -->\n"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_tree(root: Path) -> dict[str, tuple[int, str]]:
    if not root.exists():
        return {}
    out: dict[str, tuple[int, str]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            out[str(p.relative_to(root))] = (p.stat().st_mtime_ns, sha256_file(p))
    return out


def copy_pdfs(pdfs: list[Path], dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for p in pdfs:
        shutil.copy2(p, dst / p.name)


def run_batch(
    bin_path: str,
    in_dir: Path,
    out_dir: Path,
    img_dir: Path,
    extra_args: list[str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], float]:
    out_dir.mkdir(parents=True, exist_ok=True)
    # `--force` y `--images-dir` son opciones globales: van antes del subcomando.
    cmd = [bin_path, "--images-dir", str(img_dir)]
    if extra_args and "--force" in extra_args:
        cmd.append("--force")
    cmd += ["batch", str(in_dir), "--output-dir", str(out_dir)]
    if extra_args:
        cmd += [a for a in extra_args if a != "--force"]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc, time.perf_counter() - t0


def check_skip_existing(bin_path: str, pdfs: list[Path], root: Path) -> tuple[bool, str]:
    in_dir, out_dir, img_dir = root / "skip_in", root / "skip_out", root / "skip_img"
    copy_pdfs(pdfs[:2], in_dir)

    proc1, _ = run_batch(bin_path, in_dir, out_dir, img_dir)
    if proc1.returncode != 0:
        return False, f"Primera pasada falló (exit={proc1.returncode}): {proc1.stderr.strip()}"

    md_files = sorted(out_dir.rglob("*.md"))
    if len(md_files) < len(pdfs[:2]):
        return False, f"Faltan .md tras primera pasada ({len(md_files)}/{len(pdfs[:2])})."

    target = md_files[0]
    target.write_text(target.read_text(encoding="utf-8") + SENTINEL, encoding="utf-8")
    before = snapshot_tree(out_dir)

    time.sleep(0.15)
    proc2, _ = run_batch(bin_path, in_dir, out_dir, img_dir, ["--skip-existing"])
    if proc2.returncode != 0:
        return False, f"Pasada --skip-existing falló (exit={proc2.returncode}): {proc2.stderr.strip()}"

    after_skip = snapshot_tree(out_dir)
    if before != after_skip:
        changed = [k for k in set(before) | set(after_skip) if before.get(k) != after_skip.get(k)]
        return False, f"--skip-existing modificó/reescribió ficheros: {changed}"
    if SENTINEL not in target.read_text(encoding="utf-8"):
        return False, "--skip-existing sobrescribió el fichero con marcador."

    time.sleep(0.15)
    proc3, _ = run_batch(bin_path, in_dir, out_dir, img_dir, ["--force"])
    if proc3.returncode != 0:
        return False, f"Pasada --force falló (exit={proc3.returncode}): {proc3.stderr.strip()}"
    if SENTINEL in target.read_text(encoding="utf-8"):
        return False, "--force no regeneró el fichero con marcador."

    # Informativo: precedencia cuando se combinan ambos flags
    target.write_text(target.read_text(encoding="utf-8") + SENTINEL, encoding="utf-8")
    time.sleep(0.15)
    proc4, _ = run_batch(bin_path, in_dir, out_dir, img_dir, ["--skip-existing", "--force"])
    precedence = (
        "unknown"
        if proc4.returncode != 0
        else ("--skip-existing gana" if SENTINEL in target.read_text(encoding="utf-8") else "--force gana")
    )
    return True, f"idempotencia OK (mtime_ns + sha256 intactos), --force regenera OK (combinados: {precedence})"


def check_workers_determinism(
    bin_path: str,
    pdfs: list[Path],
    workers: int,
    root: Path,
) -> tuple[bool, str]:
    in_dir = root / "det_in"
    copy_pdfs(pdfs, in_dir)

    out1, img1 = root / "det_out_w1", root / "det_img_w1"
    outn, imgn = root / "det_out_wn", root / "det_img_wn"

    p1, t1 = run_batch(bin_path, in_dir, out1, img1, ["--workers", "1"])
    pn, tn = run_batch(bin_path, in_dir, outn, imgn, ["--workers", str(workers)])
    if p1.returncode != 0 or pn.returncode != 0:
        return (
            False,
            f"Falló ejecución (w1={p1.returncode}, w{workers}={pn.returncode}): "
            f"{(p1.stderr + pn.stderr).strip()}",
        )

    def hashes_only(snap: dict[str, tuple[int, str]]) -> dict[str, str]:
        return {k: v[1] for k, v in snap.items()}

    md1, mdn = hashes_only(snapshot_tree(out1)), hashes_only(snapshot_tree(outn))
    im1, imn = hashes_only(snapshot_tree(img1)), hashes_only(snapshot_tree(imgn))

    if md1 != mdn:
        diff = [k for k in set(md1) | set(mdn) if md1.get(k) != mdn.get(k)]
        return False, f"Diferencias en .md entre --workers 1 y {workers}: {diff[:5]}"
    if im1 != imn:
        diff = [k for k in set(im1) | set(imn) if im1.get(k) != imn.get(k)]
        return False, f"Diferencias en imágenes entre --workers 1 y {workers}: {diff[:5]}"

    return True, f"determinista byte a byte ({len(md1)} .md, {len(im1)} imgs; w1={t1:.2f}s, w{workers}={tn:.2f}s)"


def check_partial_failure(bin_path: str, pdfs: list[Path], root: Path) -> tuple[bool, str]:
    in_dir, out_dir, img_dir = root / "fail_in", root / "fail_out", root / "fail_img"
    good = pdfs[:2]
    copy_pdfs(good, in_dir)

    corrupt = in_dir / "corrupto-test.pdf"
    corrupt.write_bytes(b"%PDF-1.7\n1 0 obj\n<< /broken >>\n%%EOF\n")

    tested = ["corrupto-test"]
    qpdf = shutil.which("qpdf")
    if qpdf:
        enc = in_dir / "cifrado-test.pdf"
        qp = subprocess.run(
            [qpdf, "--encrypt", "userpass", "ownerpass", "256", "--", str(good[0]), str(enc)],
            capture_output=True,
            check=False,
        )
        if qp.returncode in (0, 3) and enc.is_file():
            tested.append("cifrado-test")

    proc, _ = run_batch(bin_path, in_dir, out_dir, img_dir)
    issues: list[str] = []
    if proc.returncode == 0:
        issues.append("batch devolvió código 0 pese a incluir PDFs inválidos/cifrados")

    for gp in good:
        md = out_dir / f"{gp.stem}.md"
        if not md.is_file() or md.stat().st_size == 0:
            issues.append(f"el PDF sano {gp.name} no produjo un .md no vacío")

    stderr_l = proc.stderr.lower()
    for name in tested:
        if name not in stderr_l:
            issues.append(f"stderr no mencionó el fichero problemático '{name}'")

    if issues:
        return False, "; ".join(issues)
    return True, f"exit={proc.returncode}, sanos OK ({len(good)}/{len(good)}), stderr avisó de {tested}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verifica contratos de pdf-to-md batch.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directorio con PDFs reales sanos.")
    parser.add_argument("--bin", default="pdf-to-md", help="Binario pdf-to-md (default: pdf-to-md en PATH).")
    parser.add_argument("--workers", type=int, default=4, help="Valor N para probar determinismo (default: 4).")
    parser.add_argument("--sample-count", type=int, default=4, help="PDFs a usar para determinismo (default: 4).")
    args = parser.parse_args()

    if not shutil.which(args.bin) and not Path(args.bin).is_file():
        print(f"No se encontró el binario: {args.bin}", file=sys.stderr)
        return 2

    all_pdfs = sorted(
        (p for p in args.input_dir.glob("*.pdf") if p.is_file()),
        key=lambda p: p.stat().st_size,
    )
    if len(all_pdfs) < 2:
        print(f"Se necesitan al menos 2 PDFs en {args.input_dir}", file=sys.stderr)
        return 2

    sample_det = all_pdfs[: max(2, min(args.sample_count, len(all_pdfs)))]
    with tempfile.TemporaryDirectory(prefix="pdf-to-md-batch-check-") as tmp:
        root = Path(tmp)
        checks = [
            ("skip_existing", check_skip_existing(args.bin, all_pdfs, root)),
            ("workers_determinism", check_workers_determinism(args.bin, sample_det, args.workers, root)),
            ("partial_failure", check_partial_failure(args.bin, all_pdfs, root)),
        ]

    failed = False
    for name, (ok, msg) in checks:
        tag = "PASS" if ok else "FAIL"
        if not ok:
            failed = True
        print(f"[{tag}] {name}: {msg}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())