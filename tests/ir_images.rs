//! `engine::extract` debe rellenar `Image::ocr` y `Image::duplicate`.
//!
//! Antes de la convergencia sobre el IR, `extract` dejaba `ocr: None` y
//! `duplicate: false` en toda imagen, así que la ruta IR no ejecutaba nunca
//! `ocrs`. Aquí se comprueba con un stream Group 4 real (el mismo fixture de
//! `tests/ccitt.rs`): si el cableado falla, el OCR sale vacío.

use std::path::PathBuf;

use anyhow::{Context, Result};
use lopdf::Document;
use pdf_to_md::engine;

const WIDTH: usize = 1728;
const HEIGHT: usize = 256;

fn fixture() -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/ccitt.g4");
    std::fs::read(&path).expect("fixture ccitt.g4")
}

/// Un PDF de `pages` páginas que comparten el mismo XObject de imagen.
///
/// Compartir el `xref` es lo que activa la deduplicación global por firma
/// (REQ-EXT-9): la segunda aparición queda marcada como duplicada.
fn pdf(pages: usize) -> Vec<u8> {
    let data = fixture();
    let kids: String = (0..pages)
        .map(|i| format!("{} 0 R", 3 + i))
        .collect::<Vec<_>>()
        .join(" ");
    let mut out = format!(
        r#"%%PDF-1.4
 1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
 2 0 obj << /Type /Pages /Kids [{kids}] /Count {pages} >> endobj
"#,
    )
    .into_bytes();

    for i in 0..pages {
        let id = 3 + i;
        let content = 3 + pages + i;
        out.extend_from_slice(
            format!(
                "{id} 0 obj << /Type /Page /Parent 2 0 R \
 /MediaBox [0 0 {WIDTH} {HEIGHT}] \
 /Resources << /XObject << /Im1 100 0 R >> >> /Contents {content} 0 R >> endobj\n"
            )
            .as_bytes(),
        );
        out.extend_from_slice(
            format!(
                "{content} 0 obj << /Length {} >>\nstream\nq {WIDTH} 0 0 {HEIGHT} 0 0 cm /Im1 Do Q\nendstream\nendobj\n",
                data.len(),
            )
            .as_bytes(),
        );
    }

    // El XObject compartido, al final.
    out.extend_from_slice(
        format!(
            "100 0 obj << /Type /XObject /Subtype /Image /Width {WIDTH} \
 /Height {HEIGHT} /ColorSpace /DeviceGray /BitsPerComponent 1 \
 /Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns {WIDTH} /Rows {HEIGHT} >> \
 /Length {} >>\nstream\n",
            data.len(),
        )
        .as_bytes(),
    );
    out.extend_from_slice(&data);
    out.extend_from_slice(b"endstream\nendobj\n");
    out.extend_from_slice(
        format!(
            "trailer << /Size {} /Root 1 0 R >>\nstartxref\n0\n%%EOF\n",
            101 + pages
        )
        .as_bytes(),
    );
    out
}

fn images(doc: &Document) -> Vec<pdf_to_md::ir::Image> {
    let ir = engine::extract(doc).expect("extract");
    ir.images()
        .into_iter()
        .map(|(_, img)| img.clone())
        .collect()
}

/// Una imagen con texto suficiente debe llegar OCRizada al IR.
#[test]
fn extract_fills_the_ocr_of_an_image() {
    let doc = Document::load_mem(&pdf(1)).expect("PDF de una página");
    let imgs = images(&doc);

    assert_eq!(imgs.len(), 1, "una imagen en el IR");
    let ocr = imgs[0].ocr.as_ref().expect("el IR debe llevar OCR");
    assert!(!imgs[0].duplicate, "la primera aparición no es duplicada");
    assert!(
        ocr.text.contains("HOLA") || ocr.text.contains("MUNDO"),
        "el OCR no recuperó el texto: {:?}",
        ocr.text
    );
    assert!(!ocr.words.is_empty(), "sin palabras reconocidas");
    assert_eq!(ocr.engine, "ocrs");
}

/// La misma imagen en dos páginas: la segunda queda marcada como duplicada.
#[test]
fn a_repeated_image_is_marked_duplicate() {
    let doc = Document::load_mem(&pdf(2)).expect("PDF de dos páginas");
    let imgs = images(&doc);

    assert_eq!(imgs.len(), 2, "dos apariciones de la imagen");
    assert!(!imgs[0].duplicate, "la primera aparición no es duplicada");
    assert!(imgs[1].duplicate, "la segunda debería estar duplicada");
}
