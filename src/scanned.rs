//! Detección de PDF escaneado (REQ-EXT-5), en puro Rust.
//!
//! Un página se considera escaneada cuando su layer de texto aporta menos de
//! `threshold` caracteres alfanuméricos en las primeras `pages` páginas. El
//! conteo se hace con el motor propio (`lopdf` + `p4l`), sin `pdftotext`.

use std::path::Path;

/// Cuenta los caracteres alfanuméricos del layer de texto de las primeras
/// `pages` páginas. Devuelve `None` cuando el PDF no se puede abrir.
pub fn count_text_chars_first_pages(input_pdf: &str, pages: i64) -> Option<usize> {
    let doc = crate::engine::bind(Path::new(input_pdf)).ok()?;
    let ids: Vec<lopdf::ObjectId> = doc.get_pages().values().copied().collect();
    let n = (pages as usize).min(ids.len());

    let mut count = 0;
    for i in 0..n {
        let Ok(text) = crate::engine::page_text(&doc, i) else {
            continue;
        };
        count += text.chars().filter(|c| c.is_alphanumeric()).count();
    }
    Some(count)
}

/// Port de `pdf_seems_scanned`: un conteo desconocido asume "no escaneado".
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
        // Archivo inexistente: bind falla -> None -> false.
        assert!(!pdf_seems_scanned("/nonexistent.pdf", 2, 30));
    }

    #[test]
    fn a_text_pdf_is_not_scanned() {
        let Ok(pdf) = std::env::var("PDF_TO_MD_SMOKE_PDF") else {
            eprintln!("smoke test omitido: falta PDF_TO_MD_SMOKE_PDF");
            return;
        };
        // Un PDF con layer de texto supera el umbral por defecto (30).
        assert!(!pdf_seems_scanned(&pdf, 2, 30));
    }

    #[test]
    fn a_scan_is_scanned() {
        let Ok(pdf) = std::env::var("PDF_TO_MD_SMOKE_SCAN") else {
            eprintln!("smoke test omitido: falta PDF_TO_MD_SMOKE_SCAN");
            return;
        };
        // Un escaneo puro queda por debajo del umbral.
        assert!(pdf_seems_scanned(&pdf, 2, 30));
    }
}
