# pdf-to-md

Convert PDFs to Markdown with a single self-contained binary.

Pure Rust: `lopdf` for the PDF objects, an own content-stream interpreter, and
`ocrs` for OCR with the models embedded in the binary. No `poppler`, no
`pdftotext`, no `tesseract`, no Python at runtime, no network.

## Quick Start

```bash
cargo build --release
./target/release/pdf-to-md convert input/Doc.pdf output/Doc.md
```

Or take a prebuilt binary from the [releases](https://github.com/newuni/pdf-to-md/releases).

Subcommands:

```bash
pdf-to-md convert <in.pdf> [out.md]   # Markdown (default command)
pdf-to-md batch <dir>... --recursive  # every PDF under one or more directories
pdf-to-md ir <in.pdf>                 # the document IR as JSON (debugging)
```

## How it works

The IR is the contract between extraction and rendering: `engine::extract`
turns a PDF into an `ir::Document` (blocks, tables, images with OCR) and
`md::render` turns that document into Markdown without re-reading the page.

```text
PDF  ->  engine::extract  ->  IR (src/ir.rs)  ->  md::render  ->  Markdown

                                    PDF
                                     |
                                     v
+--------------------------------------------------------------------------+
| engine::extract                                                          |
|                                                                          |
|  +-------------------------------------+  +---------------------------+  |
|  | src/engine.rs (547)                 |  | src/extract.rs (1365)     |  |
|  | builds the IR                       |  | PDF objects: images,      |  |
|  | on top of p4l                       |  | colour spaces, tints      |  |
|  +------------------+------------------+  +---------------------------+  |
|                     |                                                    |
|                     v                                                    |
|  +-------------------------------------+                                 |
|  | src/p4l/ (20 modules, 9379 lines)   |  +---------------------------+  |
|  | pure Rust port of MuPDF             |  | src/ocrs.rs (184)         |  |
|  | (content streams)                   |  | the only OCR entry point  |  |
|  | ----------------------------------- |  | lazy: a text-only PDF     |  |
|  | table.rs (1699)    edges.rs (751)   |  | never loads the models    |  |
|  | page.rs  (1315)    font.rs  (741)   |  +---------------------------+  |
|  | drawings.rs (890)  + 15 more        |                                 |
|  +-------------------------------------+                                 |
|                                                                          |
+------------------------------------+-------------------------------------+
                                     |
                                     v
                 +---------------------------------------+
                 | IR (src/ir.rs)                        |
                 | the contract between extraction       |
                 | and rendering                         |
                 +-------------------+-------------------+
                                     |
                                     v
                 +---------------------------------------+
                 | md::render (src/md.rs, 883)           |
                 | renders the IR to Markdown            |
                 +-------------------+-------------------+
                                     |
                                     v
                                 Markdown

+--------------------------------------------------------------------------+
| Dependencies                                                             |
|   lopdf (PDF objects)     ocrs + rten (OCR)     fax (CCITT)              |
|   image (PNG/JPEG)        clap                  serde                    |
+--------------------------------------------------------------------------+
| Ceilings: binary <= 25 MB  |  no external binaries  |  no network        |
+--------------------------------------------------------------------------+
```

Line counts are as of `rust-v0.2.3`; the roles do not change with a refactor.

OCR is lazy: a text-only PDF never loads the models, and `--no-image-ocr`
short-circuits before instantiating the engine.

## Constraints

- **≤ 25 MB** for the release binary (`REQ-PERF-1`); 21.12 MB as of `rust-v0.2.3`.
- No external binaries at runtime; the OCR models ship inside it.
- Specs under `wiki/specs/` are normative; `wiki/status.md` records what was
  done and with which evidence.

### Known limits

- `ocrs` omits roughly 1.8 % of accented letters and `ñ` in Spanish scans
  (`REQ-VAL-5`, `tools/val5.py`); a downstream LLM usually reconstructs them.
- An unsupported filter (`JBIG2Decode`, `JPXDecode`) or an unknown colour space
  (`/DeviceN`) warns on stderr, deduplicated per xref, instead of failing silently.
- `/Encrypt`: an owner-only password still converts; a user password fails with
  exit code 1.

Measured on Apple Silicon (arm64), `--release` (`008-performance`), as of `rust-v0.2.3`.
The two text figures are digital PDFs without OCR; expect the scanned row, not the text
row, when the models load:

| | |
| --- | --- |
| Text PDF, 114 pages with tables | 4.71 s (24 pages/s), 224 MB RSS |
| Text PDF, 15 pages | 0.31 s (48 pages/s) |
| Scanned PDF with OCR | 3 pages/s |
| Binary startup | ~10 ms |

Throughput depends on the document; the two text figures above are the measured range,
not a benchmark.

## Repository Layout

- `src/`: the library. `tests/`: the integration tests. `models/`: the
  embedded OCR weights. `examples/`: debugging binaries.
- `input/`: input PDFs (typically internal, do not commit large files).
- `output/`: generated Markdown artifacts.
- `reference/`: goldens (`<stem>.md` per sample, plus the reference PNGs).
- `samples/`: small PDFs for regression checks.
- `tools/`: validation harness (`harness.py`), batch auditor (`audit_batch.py`)
  and measurement scripts.
- `wiki/specs/`: specification-driven development specs.
- `wiki/status.md`: task-by-task state with evidence (local, not versioned).

## Development

```bash
cargo test          # unit and integration tests
cargo build --release
```

`tools/harness.py` compares the binary against the goldens in `reference/` and
reports a text-completeness ratio per PDF. It needs no Python packages:

```bash
python3 tools/harness.py            # pass/fail per PDF
python3 tools/harness.py --oracle --update   # regenerate the goldens
```

`tools/val5.py` measures OCR accuracy (`REQ-VAL-5`) against the text layer of
the original scan.

## Usage

`--images-dir` writes each image as a PNG and links it from the Markdown. Without
it the images keep the `#img-N` anchor and nothing touches the disk:

```bash
pdf-to-md --images-dir images/ input/Doc.pdf output/Doc.md
```

Image OCR is on by default. Disable only if needed:

```bash
pdf-to-md --no-image-ocr input/Doc.pdf output/Doc.md
```

When text is extracted from an image it is inserted near the image context:

```md
[OCR_IMAGE page=3 index=2]
...texto extraido por OCR...
[/OCR_IMAGE]
```

Bulk conversion:

```bash
pdf-to-md batch input --output-dir output --recursive --workers 4
```

`--force` overwrites an existing output. It is a global flag, so it precedes the
subcommand:

```bash
pdf-to-md --force batch input --output-dir output --recursive
```

A word split by a line break is joined when the whole form exists elsewhere in the
document, so `ins-\ntructions` renders as `instructions`. The rule is conservative: a
compound keeps its hyphen (`sequence-aligned`), a path or a URL is never de-hyphenated,
and a word that appears only split stays split.

## Security

Even for internal PDFs, consider running the conversion in a sandbox (container,
no network, resource limits) if you process untrusted files. Embedded scripts are
stripped, but metadata remains.

## Responsible Use

Use this project only for lawful, authorized purposes.

## Third-Party Services & Trademarks

Third-party names and trademarks belong to their respective owners; no
affiliation is implied.