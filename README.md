# pdf-to-md

Convert PDFs to Markdown. Two implementations live in this repository:

- **`rust/`** — the v2 direction: a single self-contained binary, no external
  binaries and no Python at runtime.
- **`pdf_to_md/`** — the original Python package, kept working while the Rust
  port converges.

## Rust binary (v2 direction)

Pure Rust: `lopdf` for the PDF objects, an own content-stream interpreter,
`ocrs` for OCR with the models embedded in the binary. No `poppler`, no
`pdftotext`, no `tesseract`, no network.

Build and run:

```bash
cd rust
cargo build --release
./target/release/pdf-to-md convert input/Doc.pdf output/Doc.md
```

Subcommands:

```bash
pdf-to-md convert <in.pdf> [out.md]   # Markdown (default command)
pdf-to-md batch <dir>... --recursive  # every PDF under one or more directories
pdf-to-md ir <in.pdf>                 # the document IR as JSON (debugging)
```

The IR is the contract between extraction and rendering: `engine::extract`
turns a PDF into an `ir::Document` (blocks, tables, images with OCR) and
`md::render` turns that document into Markdown.

Constraints this binary keeps:

- **≤ 25 MB** for the release binary (`REQ-PERF-1`); currently ~21.5 MB.
- No external binaries at runtime; the OCR models ship inside it.
- Specs under `wiki/specs/` are normative; `wiki/status.md` records what was
  done and with which evidence.

Measured on Apple Silicon, `--release` (`008-performance`):

| | |
| --- | --- |
| PDF de texto | 9 páginas/s |
| PDF escaneado con OCR | 3 páginas/s |
| Arranque del binario | ~10 ms |

The Python backends (`poppler`, `docling`) and the `tesseract` runner are gone:
the Rust pipeline needs no external binary.

## Features (Python package)

- Multiple backends: `poppler`, `pymupdf4llm`, `docling`, `auto`
- Image OCR enabled by default (local `tesseract`, when available)
- Sensible defaults for repo workflows (`input/`, `output/`)
- Clear failures when external dependencies are missing

## Quick Start

### Using uvx (recommended)

Run directly without installing:

```bash
uvx --from git+https://github.com/newuni/pdf-to-md pdf-to-md input/Doc.pdf
```

### Using pip

Install from GitHub:

```bash
pip install git+https://github.com/newuni/pdf-to-md
pdf-to-md input/Doc.pdf
```

Install with optional backends:

```bash
pip install "pdf-to-md[full] @ git+https://github.com/newuni/pdf-to-md"
```

### Using the script directly

```bash
git clone https://github.com/newuni/pdf-to-md
cd pdf-to-md
python3 scripts/convert_pdf.py input/Doc.pdf output/Doc.md
```

### Using Docker (recommended)

Build a full image with all recommended dependencies (backends + OCR):

```bash
docker build -t pdf-to-md:full --build-arg EXTRAS=full .
```

Convert a PDF from your current directory:

```bash
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD":/work -w /work pdf-to-md:full input/Doc.pdf output/Doc.md
```

Convert a PDF from any local path:

```bash
PDF="/absolute/path/to/Doc.pdf"
OUT="/absolute/path/to/Doc.md"

docker run --rm \
  -v "$(dirname "$PDF")":/in \
  -v "$(dirname "$OUT")":/out \
  pdf-to-md:full \
  "/in/$(basename "$PDF")" "/out/$(basename "$OUT")"
```

For `--backend docling --docling-ocr`, the CLI prefers `tesseract` OCR when
available (`PDF_TO_MD_DOCLING_PREFER_TESSERACT_OCR=1` by default), which keeps
rootless Docker runs stable.

Optional minimal image (fewer dependencies, less OCR capability):

```bash
docker build -t pdf-to-md .
```

## Backends

- `auto`: prefers `docling`, then `pymupdf4llm`, then `poppler` (based on availability).
- `poppler`: uses `pdftohtml`/`pdftotext` and a conservative cleanup pass.
- `pymupdf4llm`: direct Markdown via PyMuPDF4LLM.
- `docling`: better layout/structure extraction (tables, reading order).

## Repository Layout

- `rust/`: the Rust binary (`rust/src/` for the library, `rust/tests/` for the
  integration tests, `rust/models/` for the embedded OCR weights).
- `pdf_to_md/`: the Python package.
- `input/`: input PDFs (typically internal, do not commit large files).
- `output/`: generated Markdown artifacts.
- `reference/`: curated Markdown (golden expected outputs).
- `samples/`: small PDFs for regression checks.
- `tools/`: validation harness (`harness.py`) and fixture generators.
- `wiki/specs/`: specification-driven development specs (v2 direction).
- `wiki/status.md`: task-by-task state with evidence (local, not versioned).

## Development

The v2 direction is specified under `wiki/specs/` (vision, architecture,
intermediate representation, extraction, OCR, Markdown output, CLI,
validation, performance). Specs are normative: code and spec must agree, and
`wiki/status.md` records what was done and with which evidence.

Rust:

```bash
cd rust
cargo test          # unit and integration tests
cargo build --release
```

`tools/harness.py` compares the binary against the `pymupdf4llm` oracle over
`samples/` and reports a text-completeness ratio per PDF:

```bash
python3 tools/harness.py            # pass/fail per PDF
python3 tools/parity4a.py           # IR route vs the legacy route
```

## Usage

```bash
pdf-to-md --backend auto input/Doc.pdf
pdf-to-md --backend docling input/Doc.pdf output/Doc.docling.md
```

Image OCR is on by default. Disable only if needed:

```bash
pdf-to-md --no-image-ocr input/Doc.pdf output/Doc.md
```

When OCR text is extracted from an image, it is inserted near the related image
context with explicit tags:

```md
[OCR_IMAGE page=3 index=2]
...texto extraido por OCR...
[/OCR_IMAGE]
```

Bulk conversion (directories):

```bash
pdf-to-md batch input --output-dir output --recursive
pdf-to-md --backend docling batch /data/pdfs --output-dir /data/md --workers 2
```

## Installation (recommended)

Editable install:

```bash
python3 -m pip install -e .
```

With optional backends:

```bash
python3 -m pip install -e ".[docling,pymupdf4llm]"
```

## Notes

- `docling` and `poppler` depend on external binaries/environment; the CLI will fail with a clear error if something is missing.
- Docling OCR prefers `tesseract` by default when available. Set
  `PDF_TO_MD_DOCLING_PREFER_TESSERACT_OCR=0` to keep Docling's auto OCR engine.
- Image OCR uses local `tesseract` plus `pymupdf` image extraction.
- If OCR dependencies are missing, conversion still succeeds and prints a warning.

## Security

Even for internal PDFs, consider running the conversion in a sandbox (container, no network, resource limits) if you process untrusted files.


## Responsible Use

Use this project only for lawful, authorized purposes.


## Third-Party Services & Trademarks

Third-party names and trademarks belong to their respective owners; no affiliation is implied.
