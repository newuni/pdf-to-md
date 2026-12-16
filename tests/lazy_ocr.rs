//! La carga del motor OCR es perezosa (REQ-IR-9) y se puede desactivar.
//!
//! Vive en su propio fichero de integración para que corra en un proceso
//! aislado: `ocrs::is_initialized()` es un global y los demás tests sí
//! disparan OCR. Ninguno de los tests de este fichero debe activarlo.

use std::path::PathBuf;

use lopdf::Document;
use pdf_to_md::engine;

const WIDTH: usize = 1728;
const HEIGHT: usize = 256;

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

/// Un PDF de una página con una imagen Group 4 a página completa.
fn with_image() -> Vec<u8> {
    let data = std::fs::read(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/golden/ccitt.g4"),
    )
    .expect("fixture ccitt.g4");

    let mut out = format!(
        r#"%%PDF-1.4
 1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
 2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj
 3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 {WIDTH} {HEIGHT}]
   /Resources << /XObject << /Im1 100 0 R >> >> /Contents 5 0 R >> endobj
 5 0 obj << /Length {} >>
stream
q {WIDTH} 0 0 {HEIGHT} 0 0 cm /Im1 Do Q
endstream
endobj
100 0 obj << /Type /XObject /Subtype /Image /Width {WIDTH}
  /Height {HEIGHT} /ColorSpace /DeviceGray /BitsPerComponent 1
  /Filter /CCITTFaxDecode /DecodeParms << /K -1 /Columns {WIDTH} /Rows {HEIGHT} >>
  /Length {} >>
stream
"#,
        data.len(),
        data.len(),
    )
    .into_bytes();
    out.extend_from_slice(&data);
    out.extend_from_slice(b"endstream\nendobj\n");
    out.extend_from_slice(
        b"trailer << /Size 101 /Root 1 0 R >>\nstartxref\n0\n%%EOF\n",
    );
    out
}

/// `enable_ocr: false` debe cortocircuitar antes de instanciar el motor, no
/// descartar el resultado después: `--no-image-ocr` sin este cortocircuito
/// cargaría los modelos y quemaría CPU en cada imagen.
#[test]
fn disabling_ocr_short_circuits_before_loading_the_models() {
    assert!(
        !pdf_to_md::ocrs::is_initialized(),
        "el motor ya estaba cargado antes del test"
    );

    let doc = Document::load_mem(&with_image()).expect("abrir el PDF");
    let ir = engine::extract_with_options(
        &doc,
        &engine::ExtractOptions {
            ocr_min_chars: 80,
            enable_ocr: false,
        },
    )
    .expect("extract");

    let imgs = ir.images();
    assert_eq!(imgs.len(), 1, "la imagen sigue en el IR (REQ-MD-5)");
    let (_, img) = imgs[0];
    assert!(
        img.ocr.is_none(),
        "sin OCR la imagen queda sin texto: {:?}",
        img.ocr
    );
    assert!(
        !pdf_to_md::ocrs::is_initialized(),
        "--no-image-ocr cargó los modelos para nada"
    );
}