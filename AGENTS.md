# Repository Guidelines

`pdf-to-md` is a single self-contained Rust binary: a PDF in, LLM-ready Markdown
out. No Python at runtime, no external binaries, no network.

## Status Tracking Discipline (`wiki/status.md`)

- After finishing a task, update `wiki/status.md` with the real result and the
  evidence. Do not start the next task until the previous one is reflected.
- Keep the state aligned with reality (`Todo`, `Parcial`, `Pendiente`,
  `Bloqueada`) and include the next concrete action.
- A passing exit code is not proof. Report the commands run, their results and
  the limits of what was verified.

## Frozen Architecture

- One pipeline: `PDF → engine::extract → IR (src/ir.rs) → md::render`. The IR is
  the contract between extraction and rendering (`002-ir`, `005-markdown`).
- Do not reintroduce parallel pipelines, and do not add C dependencies or shell
  out to external binaries (`000-vision`).
- `src/p4l/` is the pure-Rust port of the MuPDF content-stream interpreter.
  `src/engine.rs` builds the IR on top of it; `src/md.rs` renders it.

## Budgets

- **≤ 25 MB** for the release binary (`REQ-PERF-1`); 21.12 MB as of `rust-v0.2.2`. CI
  enforces it on every run.
- **Lazy OCR**: a text-only PDF must never load the models. `ocrs::engine()` is
  the only entry point, and `tests/lazy_ocr.rs` asserts it stays unloaded.
  `ExtractOptions::enable_ocr` short-circuits before instantiating it.
- `tools/harness.py` must stay `pass=N fail=0` against the goldens in
  `reference/`. It needs no Python packages.

## Anti-Loop Protocol

- Iterate with `cargo check --message-format=short` and scoped tests
  (`cargo test --test <name>`), not the whole suite.
- **Two-strike rule** for external crate APIs (`lopdf`, `ocrs`, `rten`, `fax`):
  after two failed attempts, read the source in `~/.cargo/registry/src` instead
  of guessing method names.
- Every bug fix needs a regression test verified in reverse: it fails without the
  fix and passes with it.
- One verified milestone per turn. When a metric disagrees with expectation,
  diagnose before editing code.
- Before touching code, check the project's instructions, the requirement and the
  commands. Preserve other people's changes.

## Coding Style

- Rust idiom, 4-space indentation, `cargo fmt`.
- Prefer small, testable helpers over long procedural flows in `main()`.
- Specs under `wiki/specs/` are normative; code and spec must agree.

## Mechanical Guards

Rules the toolchain can check live in the toolchain, not in the prompt:

- `Cargo.toml` carries the BeautifulRust `lints.toml` (base) with the cast family
  allowed, since those are legitimate annotations in a geometry interpreter.
- `clippy.toml` allows `unwrap` and `print` in tests, where a panic is the assertion.
- `rustfmt.toml` pins only `edition`, so `cargo fmt --check` does not depend on
  the rustfmt version.
- CI runs `cargo fmt --check` as a hard gate and `cargo clippy --all-targets`
  warn-only. `unwrap_used` is `deny` in production, so the reliability lint is
  already enforced; what remains is stylistic. Measure live rather than trusting a
  number here: `cargo clippy --all-targets --message-format=json` and count
  `message.level == "warning"`.
- `unsafe_code = "forbid"` is the one hard lint: the crate uses no `unsafe`.

Reference figures as of `rust-v0.2.2` (2026-12-17), so a normal drift is not read as
a regression: 186 lib tests, 218 across every binary, 517 clippy warnings, 21.12 MB.
The top lints are `map_unwrap_or` (47), `manual_midpoint` (36) and `float_cmp` (36);
`unwrap_used` no longer appears among them.

## Testing

- `cargo test` covers the library and the integration tests under `tests/`.
- `tests/lazy_ocr.rs` runs in its own binary because `ocrs::is_initialized()` is
  a global and other tests do trigger OCR.
- `tools/harness.py` compares the binary against `reference/<stem>.md`;
  `--oracle --update` regenerates them (requires `pymupdf4llm`).
- `tools/val5.py` measures OCR accuracy (`REQ-VAL-5`) against the text layer of
  the original scan.

## Commit & PR Guidelines

- Imperative, descriptive subjects (`Add table cleanup step`), with a body that
  records *why*: decisions, rejected alternatives, constraints and learnings.
- Include before/after snippets or line counts so a reviewer can gauge the impact.

## Security

- Run the converter in a sandbox when handling untrusted PDFs: embedded scripts
  are stripped, but metadata remains.
- Prefer in-memory processing; audit temporary files when adding features.

## Skills

Installed in `.agents/skills/` (from `morganlinton/BeautifulRust`, MIT):

- `rust-best-practices` when writing new extraction or rendering code.
- `rust-review` before a large commit or a PR.
- `rust-port` when porting a new helper from the MuPDF reference.