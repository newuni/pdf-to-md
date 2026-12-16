# Changelog

The Rust binary takes its own version series (`rust-v*` tags). The Python
package below is retired: `pdf_to_md/`, `scripts/`, `Dockerfile` and
`pyproject.toml` are gone, and the Rust pipeline needs no external binary.

## Rust 0.1.1

- Cross-platform CI green on macOS, Linux and Windows, with the 25 MB ceiling
  enforced on every run.
- Goldens frozen in `reference/<stem>.md`; `tools/harness.py` compares against
  them without needing `pymupdf4llm`.
- Python package and Docker retired; `CHANGELOG.md` and `README.md` follow the
  Rust series.

## Rust 0.1.0

- Single self-contained binary: `lopdf`, an own content-stream interpreter and
  `ocrs` with the models embedded (21.5 MB, ceiling 25 MB).
- `convert` and `batch` render from the IR: `engine::extract` produces an
  `ir::Document` and `md::render` consumes it.
- Lazy OCR: a text-only PDF never loads the models; `--no-image-ocr`
  short-circuits before instantiating the engine.
- `CCITTFaxDecode` (Group 3/4) and 1-bit images in `raw_image`.
- Tables, spans and links in the IR; one `#` per line with the most prominent
  level.
- Page anchors `<!-- page=N -->` from 1.
- Python backends (`poppler`, `docling`) and the `tesseract` runner removed.

## Python 1.3.0 (retired)

- Bumped `docling` to >=2.158.0 and `pymupdf4llm` to >=2.2 in the `full`,
  `docling` and `pymupdf4llm` extras.
- Docker base kept at `python:3.14-slim`: `pymupdf` 2.2 requires `onnxruntime`,
  which has no Python 3.15 wheels yet (pip resolution fails on 3.15).

## 1.2.1

- Fixed rootless Docker failures for `--backend docling --docling-ocr` by
  preferring `docling --ocr-engine tesseract` when available.
- Added `PDF_TO_MD_DOCLING_PREFER_TESSERACT_OCR` (default: enabled) to control
  this behavior.
- Docker runtime env now sets `XDG_CACHE_HOME=/tmp/.cache`.
- Updated README with the new docling OCR runtime behavior.

## 1.2.0

- Added default image OCR enrichment (local tesseract) for image-heavy PDFs.
- OCR content is injected near image context using `[OCR_IMAGE ...]` blocks.
- Added `--no-image-ocr` switch to disable image OCR when needed.
- Fixed legacy CLI argument normalization for options that take values.
- Updated Docker image dependencies (`tesseract-ocr`, `tesseract-ocr-eng`,
  `tesseract-ocr-spa`, `libgl1`) and runtime env defaults for compatibility.
- README updated to recommend Docker full image and document OCR behavior.

## 1.1.0

- Repo cleanup: removed obsolete `legacy/` scripts and `install_cli.sh`.
- Documentation updated accordingly.

## 1.0.0

- Initial stable release.
- Python CLI (`pdf-to-md`) with multiple backends: `poppler`, `pymupdf4llm`, `docling`, `auto`.
- Docker support (minimal image with Poppler).
