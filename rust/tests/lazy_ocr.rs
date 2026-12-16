//! La carga del motor OCR es perezosa (REQ-IR-9).
//!
//! Vive en su propio fichero de integración para que corra en un proceso
//! aislado: `ocrs::is_initialized()` es un global y los demás tests sí
//! disparan OCR.

use lopdf::Document;
use pdf_to_md::engine;

/// Un PDF de una página, sólo texto.
fn text_only() -> Vec<u8> {
    let content = "BT /F1 12 Tf 48 700 Td (solo texto) Tj ET\n";
    format!(
        r#"%%PDF-1.4
 1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
 2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj
 3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]
   /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj
 4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj
 5 0 obj << /Length {} >>
stream
{}
endstream
endobj
trailer << /Size 6 /Root 1 0 R >>
startxref
0
%%EOF
"#,
        content.len(),
        content,
    )
    .into_bytes()
}

/// Un PDF de texto puro no carga los modelos incrustados.
#[test]
fn a_text_only_pdf_does_not_load_the_models() {
    assert!(
        !pdf_to_md::ocrs::is_initialized(),
        "el motor ya estaba cargado antes del test"
    );

    let doc = Document::load_mem(&text_only()).expect("abrir el PDF");
    let ir = engine::extract(&doc).expect("extract");

    assert_eq!(ir.pages.len(), 1);
    assert!(
        ir.images().is_empty(),
        "un PDF de texto puro no trae imágenes"
    );
    assert!(
        !pdf_to_md::ocrs::is_initialized(),
        "extract cargó el motor sin hacer falta"
    );
}