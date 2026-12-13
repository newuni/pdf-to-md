//! Tesseract OCR runner ported from `_ocr_pixmap_with_tesseract`.

use std::process::Command;

use crate::cleanup;

/// Port of `_ocr_pixmap_with_tesseract`: try psm 6 then 11, keep the best
/// (or the first result reaching `min_chars`).
#[allow(dead_code)] // wired in the image-OCR path (phase 4)
pub fn ocr_pixmap_with_tesseract(png_path: &str, lang: &str, min_chars: usize) -> String {
    let mut best = String::new();
    let mut best_score = 0usize;

    for psm in ["6", "11"] {
        let out = Command::new("tesseract")
            .args([png_path, "stdout", "-l", lang, "--psm", psm])
            .output();
        let Ok(out) = out else { continue };
        if !out.status.success() {
            continue;
        }
        let raw = String::from_utf8_lossy(&out.stdout);
        let text = cleanup::cleanup_ocr_text(&raw);
        let score = cleanup::alnum_count(&text);
        if score > best_score {
            best = text.clone();
            best_score = score;
        }
        if score >= min_chars {
            return text;
        }
    }

    best
}