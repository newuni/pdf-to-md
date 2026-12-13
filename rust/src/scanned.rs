//! Scanned-PDF detection ported from `_count_text_chars_first_pages` /
//! `pdf_seems_scanned`.

use std::process::Command;

use crate::util;

/// Count non-whitespace characters in the first `pages` pages via
/// `pdftotext`. Returns `None` when detection is unavailable.
pub fn count_text_chars_first_pages(input_pdf: &str, pages: i64) -> Option<usize> {
    util::which("pdftotext")?;
    let out = Command::new("pdftotext")
        .args([
            "-f",
            "1",
            "-l",
            &pages.to_string(),
            "-q",
            input_pdf,
            "-",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    Some(text.chars().filter(|c| !c.is_whitespace()).count())
}

/// Port of `pdf_seems_scanned`: unknown counts assume "not scanned".
pub fn pdf_seems_scanned(input_pdf: &str, pages: i64, threshold: i64) -> bool {
    match count_text_chars_first_pages(input_pdf, pages) {
        None => false,
        Some(count) => (count as i64) < threshold,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_detection_is_not_scanned() {
        // Missing file: pdftotext fails -> None -> false.
        assert!(!pdf_seems_scanned("/nonexistent.pdf", 2, 30));
    }
}