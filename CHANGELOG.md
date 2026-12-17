# Changelog

The Rust binary takes its own version series (`rust-v*` tags). The Python
package below is retired: `pdf_to_md/`, `scripts/`, `Dockerfile` and
`pyproject.toml` are gone, and the Rust pipeline needs no external binary.

## Rust 0.2.3

- A word split by a line break is joined when the whole form exists in the document. A
  syllabic cut left `instructions` rendered as `ins-\ntructions`, which hurts grep,
  embeddings and BM25 alike.
- The vocabulary is collected over the whole document, not per block: a cut leaves the
  whole word scattered across other paragraphs, headers and tables, and a per-block
  vocabulary would miss almost all of them.
- The compound set is consulted first, so `sequence-aligned` keeps its hyphen and only
  loses the break; the unhyphenated set comes second, so `multi-plicative` becomes
  `multiplicative`. That order is what keeps legitimate compounds intact.
- A soft hyphen (U+00AD) is always joined without the hyphen, since it only ever marks a
  syllable partition and never a lexical compound.
- 820 cuts in the RISE bluepaper down to 174; the rest are the unique-appearance cases
  the conservative rule is meant to leave alone.

## Rust 0.2.2

- `/Widths` as a reference: `numbers` read it without following the reference, so a
  font that stores the array in a separate object (`/Widths 345 0 R`, as the arXiv
  subsets do) got an empty table and **every** glyph advanced 1.0 em. In the
  Transformer that made `i`, `l`, `d` and `a` all advance the same 9.7634 pt, which
  descalibrated every spacing threshold in the document.
- The same flat advance was what split `We employ` into `W e employ` and
  `transduction` into `transduc tion`, so the glyph-loss and kerning issues turned out
  to share one cause.
- 61 of 4381 words diverged from `pdftotext` on the Transformer; now 22 of 4365.

## Rust 0.2.1

A patch release for three silent failures found while triaging the `empty_page`
warnings of the 22-PDF batch. All three dropped content without a trace.

- `DCTDecode` (JPEG): `lopdf` has no JPEG decoder, so `decode_filters` returned
  `Unimplemented`, `raw_image` failed and `engine.rs` did `continue`. 151
  references sat in 4 of the input PDFs. They are now decoded with `image` 0.25,
  already a dependency with the `jpeg` feature.
- `/Separation`: `color_space` bailed on any array it did not recognise. The 8
  images of the RISE bluepaper are now resolved through their tint transform,
  which is evaluated rather than guessed: the sample is ink amount, the opposite
  of `/DeviceGray` luminance, so treating raw bytes as gray would have inverted
  every figure.
- Encrypted PDFs: an owner-only PDF (empty user password) opened fine and yielded
  zero pages, so `batch` reported `converted=1` with a 0-byte `.md` and exit 0.
  `engine::bind` now retries with an empty password and only bails when the
  result still has no pages.
- An image that cannot be decoded now warns on stderr with its page and object
  number, once per object instead of once per page. The batch runs clean.
- `tools/audit_batch.py` read the chunk *after* each page anchor, but `md.rs`
  emits the anchor at the end of a page's blocks. The 23 `empty_page` warnings
  were mostly that off-by-one; 2 genuinely blank pages remain.

## Rust 0.2.0

- `ImageSerializer`: `ir::Image` carries the raster and `md.rs` used to emit
  `![figura pN-M](#img-M)` without ever writing it, so every link pointed
  nowhere. `--images-dir` now writes a real PNG per image.
- `batch` writes each PDF into its own `<stem>/` subdirectory: the deterministic
  name `fig-p{page}-{id}.png` made two PDFs overwrite each other's images.
- `unwrap_used` is `deny`, and the 57 call sites in production are gone: literal
  regexes, mathematical invariants, mutex recovery and `?` in the debug probes.
- Two panics on malformed PDFs fixed: the `ActualText` postfix was dead code
  because `end` was never decremented, and `partial_cmp` on a NaN coordinate
  panicked. Both use `total_cmp` now.
- `ocrs::recognize` takes `&OcrEngine` instead of `&mut`, so workers can share
  one engine instead of duplicating the 12,21 MB of weights.
- Smoke test over the 22 PDFs in `input/`: 22 converted, 0 failed, 326 image
  links all resolving.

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
