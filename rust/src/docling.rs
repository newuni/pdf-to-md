//! `docling` backend: shells out to the `docling` CLI, ported from
//! `convert_with_docling`.

use std::path::PathBuf;
use std::process::Command;

use anyhow::{Context, Result, bail};

use crate::scanned;
use crate::util;

/// Port of `convert_with_docling`.
pub fn convert_with_docling(
    input_pdf: &str,
    ocr: Option<bool>,
    text_sample_pages: i64,
    text_threshold: i64,
) -> Result<String> {
    if util::which("docling").is_none() {
        bail!("missing command 'docling' (install with: python3 -m pip install -U docling)");
    }

    let ocr = match ocr {
        Some(v) => v,
        None => {
            let scanned = scanned::pdf_seems_scanned(
                input_pdf,
                text_sample_pages,
                text_threshold,
            );
            if scanned {
                util::warn("PDF seems image-only (scanned). Running docling with OCR enabled.");
                true
            } else {
                false
            }
        }
    };

    let prefer_tesseract = util::env_flag("PDF_TO_MD_DOCLING_PREFER_TESSERACT_OCR", true);
    let use_tesseract = ocr && prefer_tesseract && util::which("tesseract").is_some();
    if ocr && prefer_tesseract && !use_tesseract {
        util::warn("docling OCR fallback to auto engine because 'tesseract' is not available.");
    }

    let outdir = std::env::temp_dir().join(format!(
        "pdf-to-md-docling-{}-{}",
        std::process::id(),
        rand_suffix()
    ));
    std::fs::create_dir_all(&outdir).context("creating docling output dir")?;

    let mut cmd = Command::new("docling");
    cmd.args([
        "--from",
        "pdf",
        "--to",
        "md",
        "--output",
        &outdir.to_string_lossy(),
        "--image-export-mode",
        "placeholder",
        "--no-enable-remote-services",
    ]);
    cmd.arg(if ocr { "--ocr" } else { "--no-ocr" });
    if use_tesseract {
        cmd.args(["--ocr-engine", "tesseract"]);
    }
    cmd.arg(input_pdf);

    let status = cmd.status().context("docling failed to start")?;
    anyhow::ensure!(status.success(), "docling failed");

    let mut md_files: Vec<PathBuf> = std::fs::read_dir(&outdir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "md"))
        .collect();
    md_files.sort();
    if md_files.len() != 1 {
        bail!(
            "docling produced {} Markdown files in '{}' (expected 1)",
            md_files.len(),
            outdir.display()
        );
    }

    std::fs::remove_dir_all(&outdir).ok();
    std::fs::read_to_string(&md_files[0]).context("reading docling markdown output")
}

fn rand_suffix() -> u32 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos()
}