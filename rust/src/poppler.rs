//! `poppler` backend: invoke `pdftohtml` / `pdftotext` like the Python CLI.

use std::process::Command;

use anyhow::{Context, Result, bail};

use crate::cleanup;
use crate::util;

/// Port of `convert_with_poppler`.
pub fn convert_with_poppler(input_pdf: &str) -> Result<String> {
    if util::which("pdftohtml").is_some() {
        let out = Command::new("pdftohtml")
            .args(["-q", "-i", input_pdf, "-stdout"])
            .output()
            .context("pdftohtml failed to start")?;
        anyhow::ensure!(out.status.success(), "pdftohtml failed");
        let raw = String::from_utf8_lossy(&out.stdout);
        let text = cleanup::cleanup_poppler_html(&raw);
        return Ok(cleanup::cleanup_common(&text));
    }

    if util::which("pdftotext").is_some() {
        let out = Command::new("pdftotext")
            .args(["-layout", input_pdf, "-"])
            .output()
            .context("pdftotext failed to start")?;
        anyhow::ensure!(out.status.success(), "pdftotext failed");
        let raw = String::from_utf8_lossy(&out.stdout);
        let text = cleanup::cleanup_poppler_text(&raw);
        return Ok(cleanup::cleanup_common(&text));
    }

    bail!("neither pdftohtml nor pdftotext is installed")
}