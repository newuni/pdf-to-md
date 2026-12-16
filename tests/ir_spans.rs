//! Los `spans` del IR (REQ-IR-7) y su renderizado en `md::render`.
//!
//! Un PDF mínimo con tres tamaños de fuente, una viñeta y un `/Annots` con
//! URI: suficiente para comprobar que el IR conserva el estilo, el nivel de
//! encabezado y el enlace, y que `md::render` los emite.

use lopdf::Document;
use pdf_to_md::engine;
use pdf_to_md::ir::{BlockKind, Document as Ir};
use pdf_to_md::p4l::font::TEXT_FONT_BOLD;

/// Un PDF de una página: título en 24 pt, cuerpo en 12 pt y una viñeta, con
/// un enlace sobre la tercera línea.
fn pdf() -> Vec<u8> {
    let content = "BT /F1 24 Tf 48 700 Td (Titulo de prueba) Tj ET\n\
                   BT /F2 12 Tf 48 660 Td (cuerpo de prueba) Tj ET\n\
                   BT /F2 12 Tf 48 630 Td (- vineta de prueba) Tj ET\n";
    format!(
        r#"%%PDF-1.4
 1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
 2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj
 3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]
   /Resources << /Font << /F1 4 0 R /F2 5 0 R >> >>
   /Contents 6 0 R /Annots [7 0 R] >> endobj
 4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj
 5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >> endobj
 6 0 obj << /Length {} >>
stream
{}
endstream
endobj
 7 0 obj << /Subtype /Link /Rect [40 620 300 645]
   /URI (https://example.com/x) >> endobj
trailer << /Size 8 /Root 1 0 R >>
startxref
0
%%EOF
"#,
        content.len(),
        content,
    )
    .into_bytes()
}

fn extract(bytes: &[u8]) -> Ir {
    let doc = Document::load_mem(bytes).expect("abrir el PDF");
    engine::extract(&doc).expect("extract")
}

fn text_block(ir: &Ir) -> &pdf_to_md::ir::Block {
    ir.pages[0]
        .blocks
        .iter()
        .find(|b| b.kind == BlockKind::Text)
        .expect("un bloque de texto")
}

/// El título en 24 pt es encabezado; el cuerpo en 12 pt, no.
#[test]
fn a_large_font_becomes_a_header_and_a_small_one_does_not() {
    let ir = extract(&pdf());
    let block = text_block(&ir);

    let title = block
        .spans
        .iter()
        .find(|s| s.text.contains("Titulo"))
        .expect("el título");
    let body = block
        .spans
        .iter()
        .find(|s| s.text.contains("cuerpo"))
        .expect("el cuerpo");

    assert_eq!(title.header, Some(1), "24 pt debería ser encabezado");
    assert_eq!(body.header, None, "12 pt es texto de cuerpo");
}

/// `Helvetica-Bold` marca el span en negrita.
#[test]
fn a_bold_font_marks_the_span() {
    let ir = extract(&pdf());
    let block = text_block(&ir);

    let bold = block
        .spans
        .iter()
        .find(|s| s.font.contains("Bold"))
        .expect("un span en Helvetica-Bold");
    assert_ne!(
        bold.flags & TEXT_FONT_BOLD,
        0,
        "el span en negrita no lo marca"
    );
}

/// El `/Annots` con URI llega al `href` del trozo que cubre.
#[test]
fn a_link_annotation_reaches_the_href() {
    let ir = extract(&pdf());
    let block = text_block(&ir);

    let linked = block
        .spans
        .iter()
        .find(|s| s.href.is_some())
        .expect("un trozo con enlace");
    assert_eq!(linked.href.as_deref(), Some("https://example.com/x"));
    // El resto de trozos, sin enlace.
    assert!(
        block.spans.iter().filter(|s| s.href.is_some()).count() == 1,
        "sólo un trozo debería quedar enlazado"
    );
}

/// `md::render` emite encabezado, negrita, enlace y viñeta.
#[test]
fn render_emits_headers_bold_links_and_bullets() {
    let ir = extract(&pdf());
    let md = pdf_to_md::md::render(&ir);

    assert!(md.contains("# Titulo"), "falta el encabezado: {md}");
    assert!(md.contains("**"), "falta la negrita: {md}");
    assert!(
        md.contains("](https://example.com/x)"),
        "falta el enlace: {md}"
    );
    assert!(md.contains("- vineta"), "falta la viñeta: {md}");
}

/// Un PDF de texto puro no activa el OCR: sin imágenes, sin bloques de imagen.
#[test]
fn a_text_only_pdf_has_no_image_blocks() {
    let ir = extract(&pdf());
    assert!(
        ir.pages[0]
            .blocks
            .iter()
            .all(|b| b.kind != BlockKind::Image),
        "un PDF de texto puro no debería traer imágenes"
    );
    assert!(
        ir.pages[0].blocks.iter().all(|b| b.repeated == false),
        "un bloque único no es repetido"
    );
}
